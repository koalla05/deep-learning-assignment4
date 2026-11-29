"""Blend model families with different tokenizers through character-level probabilities.

Every family's token probabilities are spread over the characters each token covers. For every token
of the reference family, each family contributes P(place) = mean of P(B)+P(I) over the covered
non-space characters and the B share P(B)/(P(B)+P(I)) at the first covered character. Families are
averaged with fixed weights over those that cover the token, and the unchanged decoder runs on the
reference offsets.
"""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ner.data import REPO, load_gold_sample, load_test_posts
from ner.encoding import model_text
from ner.evaluate import score, submission
from ner.predict import decode_all

from .folds import (
    SPLITS,
    Candidate,
    _hash,
    _json,
    _validate_csv,
    _write,
    verify_candidate,
)


def _rows(directory):
    with np.load(Path(directory) / "averaged.npz", allow_pickle=False) as z:
        out = {}
        for split in SPLITS:
            ip, off, pr = (z[f"{split}_{k}"] for k in ("indptr", "offsets", "probs"))
            out[split] = [
                (off[ip[i] : ip[i + 1]], pr[ip[i] : ip[i + 1]].astype(np.float64))
                for i in range(len(ip) - 1)
            ]
    return out


def _char_view(text, offsets, probs):
    """Per character: mean P(place) and mean B share of the tokens covering it (NaN when uncovered)."""
    clean = model_text(text)
    place = np.zeros(len(text))
    share = np.zeros(len(text))
    count = np.zeros(len(text))
    p_place = probs[:, 1] + probs[:, 2]
    b_share = np.divide(probs[:, 1], p_place, out=np.full(len(probs), 0.5), where=p_place > 0)
    for (a, b), p, s in zip(offsets, p_place, b_share):
        place[a:b] += p
        share[a:b] += s
        count[a:b] += 1
    covered = (count > 0) & np.array([not c.isspace() for c in clean], dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        place = np.where(covered, place / count, np.nan)
        share = np.where(covered, share / count, np.nan)
    return place, share


def blend_row(text, reference_offsets, family_rows, weights):
    """Blended (offsets, probs[n, 3]) on the reference tokens."""
    views = [_char_view(text, o, p) for o, p in family_rows]
    probs = np.zeros((len(reference_offsets), 3))
    for t, (a, b) in enumerate(reference_offsets):
        total = place = share = 0.0
        for (cp, cs), w in zip(views, weights):
            seg_p, seg_s = cp[a:b], cs[a:b]
            mask = ~np.isnan(seg_p)
            if not mask.any():
                continue
            total += w
            place += w * seg_p[mask].mean()
            share += w * seg_s[mask][0]
        if total == 0:
            probs[t] = (1.0, 0.0, 0.0)
            continue
        place, share = place / total, share / total
        probs[t] = (1 - place, place * share, place * (1 - share))
    return reference_offsets, probs


def blend(texts, families, weights):
    """families[0] is the reference grid; each family is a list of (offsets, probs) per text."""
    return [
        blend_row(text, rows[0][0], rows, weights)
        for text, rows in zip(texts, zip(*families))
    ]


def prepare_blend(
    name: str,
    members: list[Candidate],
    weights: list[float],
    output_root: Path,
    *,
    decoding: dict,
    label: str = "char",
    persist_probabilities: bool = False,
) -> Candidate:
    """Publish an immutable blend; optionally retain arrays for downstream snapping."""
    if len(members) != len(weights) or not members or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("members and weights must align and weights must sum to 1")
    for m in members:
        verify_candidate(m)
    official = pd.read_csv(REPO / "data/test.csv")
    test_posts = load_test_posts()
    gold = load_gold_sample()
    family = [_rows(m.directory) for m in members]
    predictions, metrics, blended = {}, {}, {}
    for split in SPLITS:
        expected = gold if split == "gold26" else test_posts[test_posts.half == split[-1]]
        texts = list(expected.text)
        if any(len(f[split]) != len(texts) for f in family):
            raise ValueError(f"Family row counts differ: {split}")
        blended[split] = blend(texts, [f[split] for f in family], weights)
        predictions[split] = decode_all(texts, blended[split], **decoding)
        metrics[split] = score(list(expected.locations), predictions[split])
    by_id = {}
    for half in "AB":
        part = test_posts[test_posts.half == half]
        by_id.update(zip(part.text_id, predictions[f"half_{half}"]))
    csv = submission(list(official.text_id), [by_id[i] for i in official.text_id]).to_csv(
        index=False
    )
    digest = hashlib.sha256(csv.encode()).hexdigest()
    filename = f"{name}_{label}_{digest[:12]}.csv"
    identity = {
        "format_version": 1,
        "model_key": name,
        "label": label,
        "members": [
            {"model_key": m.model_key, "csv_sha256": m.sha256, "manifest_sha256": _hash(m.directory / "candidate.json")}
            for m in members
        ],
        "weights": list(weights),
        "decoding": decoding,
        "metrics": metrics,
        "rows": len(official),
        "csv_filename": filename,
        "csv_sha256": digest,
    }
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"{name}_{label}"
    with tempfile.TemporaryDirectory(dir=output_root) as temp:
        stage = Path(temp) / "candidate"
        stage.mkdir()
        (stage / filename).write_text(csv, encoding="utf-8")
        official[["text_id", "text"]].to_csv(stage / "official.csv", index=False)
        if persist_probabilities:
            arrays = {}
            for split, outputs in blended.items():
                arrays[f"{split}_offsets"] = np.concatenate([o for o, _ in outputs])
                arrays[f"{split}_probs"] = np.concatenate([p for _, p in outputs])
                arrays[f"{split}_indptr"] = np.cumsum([0] + [len(o) for o, _ in outputs])
            np.savez_compressed(stage / "averaged.npz", **arrays)
        _write(stage / "metrics.json", metrics)
        identity["files"] = {p.name: _hash(p) for p in sorted(stage.iterdir())}
        _write(stage / "candidate.json", identity)
        _validate_csv(stage / filename, official)
        candidate = Candidate(destination, name, destination / filename, digest, identity)
        if destination.exists():
            if _json(destination / "candidate.json") != identity:
                raise ValueError(f"Different candidate already exists: {destination}")
        else:
            stage.rename(destination)
        verify_candidate(candidate)
    return candidate
