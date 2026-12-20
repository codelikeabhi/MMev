"""Apply a single temperature to direct text decisions without any more inference."""

import argparse
import json
from pathlib import Path

from consistency import SUBSETS, compare
from reasoning_panel import SOURCES, parse, select

from mmev.audit import LocalServer
from mmev.benchmarks import pinned_data
from mmev.review import E2B_TEMPERATURE, calibrate_text


def sets(root):
    panels = {"initial": [], "additional": []}
    seen = set()
    for name, (url, sha) in SOURCES.items():
        data = pinned_data(name, root / "reasoning", url, sha)
        for i, row in enumerate(select(name, parse(name, data), count=96)):
            if row[1] in seen:
                raise ValueError("Repeated text in calibration audit")
            seen.add(row[1])
            panels["initial" if i < 48 else "additional"].append(row)
    return panels


def run(root, server):
    info = server.info()
    if info["balance_choices"]:
        raise ValueError("Use direct, unbalanced scoring")
    tokens = 0

    def predict(request):
        nonlocal tokens
        direct = server.predict(request)
        tokens += direct.usage.total_input_tokens
        return direct, calibrate_text(request, direct, temperature=E2B_TEMPERATURE)

    results = {}
    for name, rows in sets(root).items():
        tokens = 0
        report = compare(rows, predict, SUBSETS["reasoning"])
        if report["all_reasoning"]["fixed"] or report["all_reasoning"]["regressed"]:
            raise ValueError("Calibration changed a top option")
        results[name] = dict(**report, input_tokens=tokens)
    if info != server.info():
        raise ValueError("Loaded checkpoint changed")
    return dict(head_sha256=info["head_sha256"], temperature=E2B_TEMPERATURE, **results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--calibration-only",
        action="store_true",
        help="Skip the separate exploratory routing experiment",
    )
    parser.add_argument(
        "--processor", type=Path, default=Path("checkpoints/MMev-Multimodal-E2B-v4-core")
    )
    args = parser.parse_args()
    report = run(args.data, LocalServer(args.port))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")

    if not args.calibration_only:
        from review_budget import run_budget

        budget = run_budget(args.data, args.processor, LocalServer(args.port), sets(args.data))
        with args.output.with_suffix(".budget.json").open("x", encoding="utf-8") as f:
            json.dump(budget, f, indent=2, allow_nan=False)
            f.write("\n")
