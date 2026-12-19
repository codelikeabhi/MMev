"""Command-line entry points for local inference, training and reproducible evaluation."""

import argparse
import json
import sys
from pathlib import Path

from .benchmarks import SUITES, benchmark
from .evaluation import dataset, evaluate
from .model import CHECKPOINT, REVISION, MMev
from .schema import DecisionRequest


def main():
    parser = argparse.ArgumentParser(prog="mmev")
    commands = parser.add_subparsers(dest="command", required=True)
    decide = commands.add_parser("decide", help="Score one JSON request")
    decide.add_argument("file", type=Path, help="Request file or - for stdin")
    serve = commands.add_parser("serve", help="Start a local HTTP server")
    serve.add_argument("--port", type=int, default=8009)
    train = commands.add_parser("fit", help="Train or calibrate a decision head")
    train.add_argument("--train", type=Path, help="Omit for temperature fitting alone")
    train.add_argument("--calibration", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--epochs", type=int, default=5)
    test = commands.add_parser("evaluate", help="Evaluate labeled JSONL")
    test.add_argument("file", type=Path)
    bench = commands.add_parser("benchmark", help="Run versioned public benchmark suites")
    bench.add_argument("suites", choices=list(SUITES), nargs="+")
    bench.add_argument("--limit", type=int, help="Evenly sample this many requests per suite")
    bench.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    for sub in (decide, serve, train, test, bench):
        sub.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
        sub.add_argument("--model-path", type=Path, help="Local copy of the Gemma 4 E2B checkpoint")
        sub.add_argument("--head", type=Path, help="Fitted MMev .safetensors file")
    args = parser.parse_args()
    try:
        if args.command == "decide":
            source = sys.stdin.read() if str(args.file) == "-" else args.file.read_bytes()
            request = DecisionRequest.model_validate_json(source)
        if args.command == "benchmark" and args.limit is not None and args.limit < 1:
            parser.error("Limit must be positive")
        if args.command == "serve":
            try:
                import uvicorn

                from .server import create_app
            except ImportError:
                parser.error("Install the serve extra to start the server")
        model = MMev(device=args.device, model_path=args.model_path, head=args.head)
        if args.command == "serve":
            uvicorn.run(create_app(model), host="127.0.0.1", port=args.port)
        elif args.command == "decide":
            print(model.predict(request).model_dump_json(indent=2))
        elif args.command == "fit":
            from .training import fit

            print(json.dumps(fit(model, args.train, args.calibration, args.output, args.epochs)))
        elif args.command == "evaluate":
            print(json.dumps(evaluate(model, dataset(args.file)), indent=2))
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
                            "backbone": CHECKPOINT,
                            "revision": "local" if args.model_path else REVISION,
                            "device": str(model.backbone.device),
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
