"""October holdout. Compare a joint decision with separate hemisphere readings."""

import argparse
import json
from pathlib import Path

from fresh_events import build
from zero_shot import CHECKPOINT, REVISION, WEIGHTS, fingerprint, load_model, summarize

from mmev import Choice, DecisionRequest, compare_files, media
from mmev.evaluation import distributions, labeled

FIELD = Choice(
    instructions="Which hemisphere is this event in? Use the sign of the latitude. Positive is north, negative is south.",
    criteria={"North": None, "South": None},
)


def evaluate(model, rows, root):
    trials = []
    for i, row in enumerate(rows):
        inputs = [media(root / path) for path in row["files"]]
        ex = labeled({"input": inputs, "questions": row["questions"]})
        _, p, y = next(distributions(ex, model.predict(ex.request)))
        comparison = compare_files(model, DecisionRequest(input=inputs, questions={"field": FIELD}))
        same = comparison.agreement["field"].overlap
        keys = list(ex.request.questions["hemisphere"].criteria)
        scores = {"Same": same, "Different": 1 - same}
        trials.append(
            dict(group=row["group_id"], target=y, direct=p, per_file=[scores[k] for k in keys])
        )
        if i % 10 == 0:
            print("October", i + 1, flush=True)
    result = summarize(trials, ["Different", "Same"], other="per_file")
    result.update(
        checkpoint=CHECKPOINT,
        revision=REVISION,
        weights_sha256=WEIGHTS,
        manifest_sha256=fingerprint(rows),
    )
    result["question"] = FIELD.model_dump()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/zero-shot"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.cache / "october"
    rows = build(root, october=True)
    model = load_model(args.model_path)
    result = evaluate(model, rows, root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
