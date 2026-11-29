"""Fixed 2-of-3 entity voting; preparation never contacts Kaggle.

prepare_vote("vote3", [xlmr3, mbert, mdeberta], output_root) publishes vote3_vote.
Matching uses the unchanged published scorer, including its normalization quirks.
Surface forms and entity order prefer XLM-R, then mBERT, then mDeBERTa.
"""

import ast
import hashlib
import re
import shutil
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.metric import competition_f1, published_normalize
from ner.data import load_gold_sample, load_test_posts
from ner.evaluate import score, submission
from ner.predict import decode_all

from .folds import Candidate, _hash, _validate_csv, _write, verify_candidate

FAMILIES = ("xlmr3", "mbert", "mdeberta")


def vote_row(families: list[list[str]]) -> list[str]:
    """One vote per family and normalized entity, retaining the first preferred surface."""
    if len(families) != 3:
        raise ValueError("Entity voting requires exactly three families")
    votes = Counter()
    surfaces = {}
    for entities in families:
        normalized = set()
        for entity in entities:
            key = published_normalize(entity)
            normalized.add(key)
            surfaces.setdefault(key, entity)
        votes.update(normalized)
    return [surface for key, surface in surfaces.items() if votes[key] >= 2]


def _gold_predictions(member, gold):
    with np.load(member.directory / "averaged.npz", allow_pickle=False) as arrays:
        offsets, probs, indptr = (
            arrays[f"gold26_{key}"] for key in ("offsets", "probs", "indptr")
        )
        if (
            indptr.dtype.kind not in "iu"
            or indptr.shape != (len(gold) + 1,)
            or indptr[0] != 0
            or indptr[-1] != len(probs)
            or np.any(np.diff(indptr) < 0)
            or offsets.shape != (len(probs), 2)
            or probs.shape != (len(offsets), 3)
        ):
            raise ValueError("Gold26 array rows differ from evaluation rows")
        rows = [
            (offsets[indptr[i] : indptr[i + 1]], probs[indptr[i] : indptr[i + 1]])
            for i in range(len(gold))
        ]
    return decode_all(list(gold.text), rows, **member.manifest["decoding"])


def prepare_vote(
    name: str,
    members: list[Candidate],
    output_root: Path,
    *,
    official: pd.DataFrame | None = None,
    test_posts: pd.DataFrame | None = None,
    gold: pd.DataFrame | None = None,
) -> Candidate:
    """Verify the three frozen family candidates and publish an immutable majority vote.

    Test predictions come directly from member CSVs. Gold26 uses each member's
    saved probabilities and frozen decoder, solely for reporting. Optional frames
    provide the existing tiny offline evaluation seam.
    """
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise ValueError("Invalid candidate name")
    if len(members) != 3 or {m.model_key for m in members} != set(FAMILIES):
        raise ValueError("Expected one candidate each from xlmr3, mbert, mdeberta")
    by_family = {m.model_key: m for m in members}
    members = [by_family[key] for key in FAMILIES]
    for member in members:
        verify_candidate(member)
    reference = pd.read_csv(members[0].directory / "official.csv")
    official = reference if official is None else official
    test_posts = load_test_posts() if test_posts is None else test_posts
    gold = load_gold_sample() if gold is None else gold
    if (
        official.text_id.duplicated().any()
        or test_posts.text_id.duplicated().any()
        or set(official.text_id) != set(test_posts.text_id)
        or not set(test_posts.half).issubset({"A", "B"})
        or list(test_posts.set_index("text_id").loc[list(official.text_id)].text)
        != list(official.text)
    ):
        raise ValueError("Official/evaluation row identities differ")
    family_predictions = []
    for member in members:
        member_official = pd.read_csv(member.directory / "official.csv")
        if not member_official.equals(official[["text_id", "text"]]):
            raise ValueError("Family official rows/texts differ")
        _validate_csv(member.csv_path, official)
        family_predictions.append(
            [ast.literal_eval(value) for value in pd.read_csv(member.csv_path).locations]
        )
    predictions = [vote_row(list(row)) for row in zip(*family_predictions)]
    by_id = dict(zip(official.text_id, predictions))
    split_predictions, metrics = {}, {}
    for half in "AB":
        part = test_posts[test_posts.half == half]
        split_predictions[f"half_{half}"] = [by_id[i] for i in part.text_id]
        metrics[f"half_{half}"] = score(
            list(part.locations), split_predictions[f"half_{half}"]
        )
    gold_predictions = [_gold_predictions(member, gold) for member in members]
    split_predictions["gold26"] = [
        vote_row(list(row)) for row in zip(*gold_predictions)
    ]
    metrics["gold26"] = score(list(gold.locations), split_predictions["gold26"])
    baseline = family_predictions[0]
    diagnostics = {
        "agreement_with_xlmr3": competition_f1(baseline, predictions),
        "posts_differ_from_xlmr3": sum(a != b for a, b in zip(baseline, predictions)),
        "normalized_sets_differ_from_xlmr3": sum(
            {published_normalize(x) for x in a} != {published_normalize(x) for x in b}
            for a, b in zip(baseline, predictions)
        ),
    }
    csv = submission(list(official.text_id), predictions).to_csv(index=False)
    digest = hashlib.sha256(csv.encode()).hexdigest()
    filename = f"{name}_vote_{digest[:12]}.csv"
    identity = {
        "format_version": 1,
        "model_key": name,
        "label": "vote",
        "members": [
            {
                "model_key": member.model_key,
                "csv_sha256": member.sha256,
                "manifest_sha256": _hash(member.directory / "candidate.json"),
            }
            for member in members
        ],
        "voting": {
            "minimum_families": 2,
            "normalization": "evaluation.metric.published_normalize",
            "surface_preference": list(FAMILIES),
        },
        "metrics": metrics,
        "diagnostics": diagnostics,
        "rows": len(official),
        "csv_filename": filename,
        "csv_sha256": digest,
    }
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / f"{name}_vote"
    stage = output_root / f".{name}-stage-{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        (stage / filename).write_text(csv, encoding="utf-8")
        official[["text_id", "text"]].to_csv(stage / "official.csv", index=False)
        _write(stage / "metrics.json", metrics)
        _write(stage / "predictions.json", split_predictions)
        identity["files"] = {p.name: _hash(p) for p in sorted(stage.iterdir())}
        _write(stage / "candidate.json", identity)
        _validate_csv(stage / filename, official)
        candidate = Candidate(destination, name, destination / filename, digest, identity)
        if not destination.exists():
            stage.rename(destination)
        verify_candidate(candidate)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return candidate
