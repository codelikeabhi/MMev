"""Command-line entry points for local inference, training and reproducible evaluation."""

import argparse
import json
import sys
from pathlib import Path

from .audit import LocalServer, audit, failures
from .benchmarks import SUITES, benchmark
from .evaluation import dataset, evaluate
from .model import MMev
from .schema import DecisionRequest


def fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Expected a fraction between zero and one")
    return number


def run_audit(args, model):
    cases = benchmark(args.suite, args.cache, args.limit) if args.suite else dataset(args.file)
    against = json.loads(args.against.read_bytes()) if args.against else None
    if args.against and not isinstance(against, dict):
        raise ValueError("Expected a saved MMev audit report")
    report = audit(model, cases, threshold=args.threshold, against=against)
    report["failed_checks"] = failures(
        report,
        max_new_errors=args.max_new_errors,
        min_coverage=args.min_coverage,
        max_error_rate=args.max_error_rate,
        min_pair_accuracy=args.min_pair_accuracy,
    )
    if args.save:
        args.save.parent.mkdir(exist_ok=True, parents=True)
        with args.save.open("x", encoding="utf-8") as f:
            json.dump(report, f, allow_nan=False)
    report.pop("decisions")
    print(json.dumps(report, indent=2, allow_nan=False))
    if report["failed_checks"]:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(prog="mmev")
    commands = parser.add_subparsers(dest="command", required=True)
    decide = commands.add_parser("decide", help="Score one JSON request")
    decide.add_argument("file", type=Path, help="Request file or - for stdin")
    serve = commands.add_parser("serve", help="Start a local HTTP server")
    serve.add_argument("--port", type=int, default=8009)
    train = commands.add_parser("fit", help="Train or calibrate a decision head")
    train.add_argument("--train", type=Path, help="Omit for temperature fitting alone")
    calibration = train.add_mutually_exclusive_group(required=True)
    calibration.add_argument("--calibration", type=Path)
    calibration.add_argument(
        "--calibration-suite",
        choices=[s for s in SUITES if not s.startswith("visual-")],
        help="Use this public split for calibration. Evaluate on a separate split.",
    )
    train.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=5)
    test = commands.add_parser("evaluate", help="Evaluate labeled JSONL")
    test.add_argument("file", type=Path)
    bench = commands.add_parser("benchmark", help="Run versioned public benchmark suites")
    bench.add_argument("suites", choices=list(SUITES), nargs="+")
    check = commands.add_parser(
        "audit", help="Check coverage, paired evidence and model regressions"
    )
    cases = check.add_mutually_exclusive_group(required=True)
    cases.add_argument("file", nargs="?", type=Path, help="Labeled JSONL")
    cases.add_argument("--suite", choices=list(SUITES))
    check.add_argument(
        "--threshold", type=fraction, default=0.9, help="Accept at or above this confidence"
    )
    check.add_argument("--against", type=Path, help="Reference report for the same labeled inputs")
    check.add_argument("--save", type=Path, help="Write a new JSON report with predictions")
    check.add_argument(
        "--max-new-errors", type=int, help="Limit newly accepted errors vs reference"
    )
    check.add_argument("--min-coverage", type=fraction)
    check.add_argument(
        "--max-error-rate", type=fraction, help="Maximum error fraction among accepted answers"
    )
    check.add_argument("--min-pair-accuracy", type=fraction)
    for sub in (bench, check):
        sub.add_argument("--limit", type=int, help="Evenly sample this many requests per suite")
        sub.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    for sub in (decide, serve, train, test, bench, check):
        sub.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--model", help="Hugging Face model ID or checkpoint directory")
        source.add_argument("--model-path", type=Path, help="Local checkpoint directory")
        if sub is check:
            source.add_argument("--server-port", type=int, help="Use a running MMev on 127.0.0.1")
        sub.add_argument("--revision", help="Hub commit SHA, branch or tag")
        sub.add_argument("--offline", action="store_true", help="Load model files from disk only")
        sub.add_argument("--backend", choices=["auto", "gemma", "transformers"], default="auto")
        sub.add_argument("--head", type=Path, help="Fitted MMev .safetensors file")
    args = parser.parse_args()
    try:
        if args.command == "decide":
            source = sys.stdin.read() if str(args.file) == "-" else args.file.read_bytes()
            request = DecisionRequest.model_validate_json(source)
        if args.command in ("benchmark", "audit") and args.limit is not None and args.limit < 1:
            parser.error("Limit must be positive")
        if args.command == "audit":
            if args.limit and not args.suite:
                parser.error("--limit requires --suite")
            if args.max_new_errors is not None and (not args.against or args.max_new_errors < 0):
                parser.error("--max-new-errors must be nonnegative and requires --against")
            if args.save and args.save.exists():
                parser.error("Choose a new --save path, file already exists")
            if args.server_port is not None:
                if (
                    args.head
                    or args.offline
                    or args.revision
                    or args.backend != "auto"
                    or args.device != "auto"
                ):
                    parser.error("--server-port uses the server's model settings")
                return run_audit(args, LocalServer(args.server_port))
        if args.command == "serve":
            try:
                import uvicorn

                from .server import create_app
            except ImportError:
                parser.error("Install the serve extra to start the server")
        model = MMev(
            args.model,
            device=args.device,
            model_path=args.model_path,
            head=args.head,
            backend=args.backend,
            revision=args.revision,
            offline=args.offline,
        )
        if args.command == "serve":
            uvicorn.run(create_app(model), host="127.0.0.1", port=args.port)
        elif args.command == "decide":
            print(model.predict(request).model_dump_json(indent=2))
        elif args.command == "fit":
            from .training import fit

            source = args.calibration or benchmark(args.calibration_suite, args.cache)
            print(json.dumps(fit(model, args.train, source, args.output, args.epochs)))
        elif args.command == "evaluate":
            print(json.dumps(evaluate(model, dataset(args.file)), indent=2))
        elif args.command == "audit":
            run_audit(args, model)
        else:
            for suite in args.suites:

                def progress(count, suite=suite):
                    if count == 1 or count % 10 == 0:
                        print(f"{suite} · {count} requests", file=sys.stderr, flush=True)

                result = evaluate(
                    model, benchmark(suite, args.cache, args.limit), progress=progress
                )
                print(
                    json.dumps(
                        {
                            "suite": suite,
                            "backbone": model.model_id,
                            "revision": model.revision,
                            "backend": model.backend,
                            "device": str(model.device),
                            "fitted_head": bool(args.head),
                            "temperature": model.head.temperature.item(),
                            "limit": args.limit,
                            **result,
                        }
                    ),
                    flush=True,
                )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
