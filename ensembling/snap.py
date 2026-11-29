"""Whole-word boundary repair after the frozen token/BIO decoder; no model rerun or upload."""

import ast
import hashlib
import re
import shutil
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from ner.data import load_gold_sample, load_test_posts, tools
from ner.encoding import model_text
from ner.evaluate import score, submission
from ner.predict import _words, decode_all

from .blend import _rows
from .folds import DECODING, SPLITS, Candidate, _hash, _write, verify_candidate


def decode_spans(text, offsets, probs):
    """Offsets from token/BIO decoding at 0.5, retaining only nonempty decoded surfaces.

    Like ner.predict.decode, an I decision after O starts a new span (an implicit B).
    B decisions split an active span only at the decoder's word boundary.
    """
    clean = model_text(text)
    words = _words(clean, offsets)
    is_place = probs[:, 1] + probs[:, 2] >= DECODING["threshold"]
    begins = probs[:, 1] >= probs[:, 2]
    spans, current = [], None
    for i, (a, b) in enumerate(offsets):
        new_word = i == 0 or words[i] != words[i - 1]
        if not is_place[i]:
            if current is not None:
                spans.append(current)
            current = None
        elif current is None or (new_word and begins[i]):
            if current is not None:
                spans.append(current)
            current = [int(a), int(b)]
        else:
            current[1] = int(b)
    if current is not None:
        spans.append(current)
    out = []
    for a, b in spans:
        while a < b and clean[a].isspace():
            a += 1
        while b > a and clean[b - 1].isspace():
            b -= 1
        if a < b and tools.strip_edges(text[a:b]):
            out.append((a, b))
    return out


def _word_character(text, index):
    c = text[index]
    return (
        c.isalpha()
        or c.isdigit()
        or c in "'’ʼ"
        or (
            c == "-"
            and 0 < index < len(text) - 1
            and text[index - 1].isalpha()
            and text[index + 1].isalpha()
        )
    )


def snap_spans(text, spans):
    """Expand offsets within punctuation-aware words, merge overlaps/touches, then strip edges."""
    clean = model_text(text)
    expanded = []
    for a, b in spans:
        if not 0 <= a < b <= len(text):
            raise ValueError("Span offsets must be nonempty and inside the text")
        while a > 0 and _word_character(clean, a - 1):
            a -= 1
        while b < len(text) and _word_character(clean, b):
            b += 1
        expanded.append((a, b))
    merged = []
    for a, b in sorted(expanded):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        surface = tools.strip_edges(text[a:b])
        if surface:
            a += text[a:b].index(surface)
            out.append((a, a + len(surface)))
    return out


def decode_snapped(text, offsets, probs):
    """Unique original-text surfaces after whole-word repair of decoded offsets."""
    return list(dict.fromkeys(
        text[a:b] for a, b in snap_spans(text, decode_spans(text, offsets, probs))
    ))


def _bio_counts(rows):
    transitions = posts = initial_i = tokens = 0
    for _, probs in rows:
        labels = np.where(
            probs[:, 1] + probs[:, 2] >= DECODING["threshold"],
            np.where(probs[:, 1] >= probs[:, 2], 1, 2),
            0,
        )
        count = int(np.sum((labels[:-1] == 0) & (labels[1:] == 2)))
        transitions += count
        posts += count > 0
        initial_i += bool(len(labels) and labels[0] == 2)
        tokens += len(labels)
    return {
        "o_to_i": transitions,
        "posts_with_o_to_i": posts,
        "initial_i": initial_i,
        "tokens": tokens,
    }


def prepare_snap(
    name: str, member: Candidate, output_root: Path, *, label: str = "snap",
    submission_description: str | None = None,
) -> Candidate:
    """Publish an immutable, verified snap candidate from one frozen token/BIO member."""
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", s) for s in (name, label)):
        raise ValueError("Invalid candidate name")
    verify_candidate(member)
    if member.manifest["decoding"] != DECODING:
        raise ValueError("Snapping requires the frozen token/BIO decoder at 0.5")
    official = pd.read_csv(member.directory / "official.csv")
    posts, gold = load_test_posts(), load_gold_sample()
    if (
        posts.text_id.duplicated().any()
        or set(posts.text_id) != set(official.text_id)
        or list(posts.set_index("text_id").loc[list(official.text_id)].text)
        != list(official.text)
    ):
        raise ValueError("Official/evaluation row identities differ")
    rows = _rows(member.directory)
    predictions, baseline, metrics, baseline_metrics, bio = {}, {}, {}, {}, {}
    by_id, before_by_id = {}, {}
    for split in SPLITS:
        frame = gold if split == "gold26" else posts[posts.half == split[-1]]
        texts = list(frame.text)
        if len(rows[split]) != len(texts):
            raise ValueError(f"Saved row count differs: {split}")
        baseline[split] = decode_all(texts, rows[split], **DECODING)
        predictions[split] = [
            decode_snapped(text, offsets, probs)
            for text, (offsets, probs) in zip(texts, rows[split])
        ]
        for text, (offsets, probs), original in zip(texts, rows[split], baseline[split]):
            reproduced = list(dict.fromkeys(
                surface for a, b in decode_spans(text, offsets, probs)
                if (surface := tools.strip_edges(text[a:b]))
            ))
            if reproduced != original:
                raise ValueError(f"Offset decoder differs from frozen decoder: {split}")
        metrics[split] = score(list(frame.locations), predictions[split])
        baseline_metrics[split] = score(list(frame.locations), baseline[split])
        bio[split] = _bio_counts(rows[split])
        if split != "gold26":
            by_id.update(zip(frame.text_id, predictions[split]))
            before_by_id.update(zip(frame.text_id, baseline[split]))
    before = [before_by_id[i] for i in official.text_id]
    after = [by_id[i] for i in official.text_id]
    frozen = [ast.literal_eval(s) for s in pd.read_csv(member.csv_path).locations]
    if before != frozen:
        raise ValueError("Saved arrays do not reproduce the frozen submission")
    changes = []
    for row, old, new in zip(official.itertuples(), before, after):
        if old != new:
            changes.append({
                "text_id": int(row.text_id),
                "text": row.text,
                "before": old,
                "after": new,
                "removed": [s for s in old if s not in new],
                "added": [s for s in new if s not in old],
            })
    drops = {
        split: metrics[split]["f1"] - baseline_metrics[split]["f1"]
        for split in SPLITS
    }
    diagnostics = {
        "baseline_metrics": baseline_metrics,
        "f1_delta": drops,
        "bio_decisions": bio,
        "test_o_to_i": sum(bio[s]["o_to_i"] for s in ("half_A", "half_B")),
        "entities_before": sum(map(len, before)),
        "entities_after": sum(map(len, after)),
        "empty_rows_before": sum(not p for p in before),
        "empty_rows_after": sum(not p for p in after),
        "posts_changed": len(changes),
        "gate_failed": len(changes) > 40 or any(d < -0.005 for d in drops.values()),
        "changes": changes,
    }
    csv = submission(list(official.text_id), after).to_csv(index=False)
    digest = hashlib.sha256(csv.encode()).hexdigest()
    filename = f"{name}_{label}_{digest[:12]}.csv"
    identity = {
        "format_version": 1,
        "model_key": name,
        "label": label,
        "members": [{
            "model_key": member.model_key,
            "csv_sha256": member.sha256,
            "manifest_sha256": _hash(member.directory / "candidate.json"),
            "probabilities_sha256": _hash(member.directory / "averaged.npz"),
        }],
        "decoding": DECODING,
        "postprocessing": {
            "operation": "whole_word_snap",
            "word_characters": "letters, digits, ' ’ ʼ, hyphen between letters",
            "merge": "overlap_or_touch",
            "strip_edges": "ner.data.tools.strip_edges",
        },
        "metrics": metrics,
        "diagnostics": diagnostics,
        "rows": len(official),
        "csv_filename": filename,
        "csv_sha256": digest,
    }
    if submission_description is not None:
        if not isinstance(submission_description, str) or not submission_description.strip():
            raise ValueError("Submission description must be nonempty text")
        identity["submission_description"] = submission_description
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"{name}_{label}"
    stage = output_root / f".{name}-stage-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        (stage / filename).write_text(csv, encoding="utf-8")
        official[["text_id", "text"]].to_csv(stage / "official.csv", index=False)
        _write(stage / "metrics.json", metrics)
        _write(stage / "predictions.json", predictions)
        _write(stage / "diagnostics.json", diagnostics)
        identity["files"] = {p.name: _hash(p) for p in sorted(stage.iterdir())}
        _write(stage / "candidate.json", identity)
        candidate = Candidate(destination, name, destination / filename, digest, identity)
        if not destination.exists():
            stage.rename(destination)
        verify_candidate(candidate)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return candidate
