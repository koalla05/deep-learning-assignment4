"""Average the saved test-set probabilities of several runs into one submission, without weights.

Built for notebook 07, where the lr 2e-5 fold-0 run lost its model weights to a full Drive but
kept its probabilities. `ner.cv.fold_average` refuses such a run because it verifies the weight
checksum; this script makes the same row, text and label checks without that one.

Only use it on our own training outputs: `probs.pkl` is a pickle.

    python transformers/fold0_ensemble.py probs_lr2e-5.pkl probs_lr3e-5.pkl \
        --names "lr 2e-5" "lr 3e-5" --out transformers/artifacts/fold0-ensemble
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ner.data import load_test_posts  # noqa: E402
from ner.evaluate import eval_sets, score, submission  # noqa: E402
from ner.postprocess import drop_country  # noqa: E402
from ner.predict import average_probs, decode_all  # noqa: E402

SETS = ("half_A", "half_B", "gold26")


def check_members(saved):
    """Same rows, texts and labels in every member, matching the current evaluation sets."""
    current = eval_sets(None)
    for member in saved:
        if member["labels"] != saved[0]["labels"]:
            raise ValueError("ensemble label order differs")
        for key in SETS:
            if member["sets"][key] != saved[0]["sets"][key]:
                raise ValueError(f"ensemble texts differ for {key}")
            if member["rows"][key] != saved[0]["rows"][key]:
                raise ValueError(f"ensemble rows differ for {key}")
            if member["sets"][key] != current[key][0]:
                raise ValueError(f"current evaluation text order differs for {key}")
    return {key: current[key][1] for key in SETS}


def predict(members, texts, aggregation="token", kaggle_rules=False):
    probs = {key: average_probs([m["probs"][key] for m in members]) for key in SETS}
    preds = {key: decode_all(texts[key], probs[key], aggregation=aggregation) for key in SETS}
    if kaggle_rules:
        preds = {key: [drop_country(places) for places in rows] for key, rows in preds.items()}
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("probs", nargs="+", type=Path, help="probs.pkl of each member run")
    parser.add_argument("--names", nargs="+", help="labels for the members in the score table")
    parser.add_argument("--out", type=Path, required=True, help="directory for the outputs")
    parser.add_argument(
        "--aggregation",
        default="token",
        choices=["token", "first", "mean", "max"],
        help="per-token or per-word decision (ner.predict.decode)",
    )
    parser.add_argument(
        "--kaggle-rules",
        action="store_true",
        help="drop «Україна» (ner.postprocess); raised gold26 but lowered the public score",
    )
    args = parser.parse_args()
    options = {"aggregation": args.aggregation, "kaggle_rules": args.kaggle_rules}
    names = args.names or [p.stem for p in args.probs]
    if len(names) != len(args.probs):
        raise SystemExit("--names needs one label per probs file")

    saved = []
    for path in args.probs:
        with path.open("rb") as stream:
            saved.append(pickle.load(stream))
    truth = check_members(saved)
    texts = saved[0]["sets"]

    results = {}
    for name, member in zip(names, saved):
        preds = predict([member], texts, **options)
        results[name] = {key: score(truth[key], preds[key]) for key in SETS}
    preds = predict(saved, texts, **options)
    results["ensemble"] = {key: score(truth[key], preds[key]) for key in SETS}

    test = load_test_posts()
    by_id = {}
    for half in "AB":
        by_id.update(zip(test[test.half == half].text_id, preds[f"half_{half}"]))
    sub = submission(list(test.text_id), [by_id[t] for t in test.text_id])

    args.out.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.out / "submission.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    (args.out / "members.json").write_text(
        json.dumps({"members": dict(zip(names, map(str, args.probs))), **options}, indent=2) + "\n"
    )
    for name, result in results.items():
        print(f"{name:10s}", "  ".join(f"{key} {result[key]['f1']:.4f}" for key in SETS))
    print(f"{len(sub)} rows -> {args.out / 'submission.csv'}")


if __name__ == "__main__":
    main()
