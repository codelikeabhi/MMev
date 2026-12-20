"""Command-line entry points for local inference, training and reproducible evaluation."""

import argparse
import json
import sys
from pathlib import Path

from .audio import GemmaAudioEncoder, noise_augmentation
from .audio_depth import fit_audio, fit_sound, folded_audio, load_audio
from .audit import LocalServer, audit, failures
from .benchmarks import SUITES, benchmark
from .evaluation import dataset, evaluate
from .media import media
from .model import MMev
from .schema import DecisionRequest
from .sound_models import MODELS, SoundEncoder
from .specialist import Specialist


def fraction(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("Expected a fraction between zero and one")
    return number


def run_audit(args, model):
    cases = (
        benchmark(args.suite, args.cache, args.limit, esc_fold=args.esc_fold)
        if args.suite
        else dataset(args.file)
    )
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
    serve = commands.add_parser("serve", help="Run the local model API and playground")
    serve.add_argument("--port", type=int, default=8009)
    playground = commands.add_parser(
        "playground", help="Open the multimodal workspace and switch local models"
    )
    playground.add_argument("--port", type=int, default=8010)
    playground.add_argument("--cache", type=Path, default=Path.home() / ".cache/mmev/playground")
    playground.add_argument("--offline", action="store_true", help="Use cached bundles only")
    playground.add_argument(
        "--model-path",
        type=Path,
        action="append",
        help="Local MMev or Transformers folder. Repeat to add more models.",
    )
    listen = commands.add_parser(
        "classify-audio", help="Apply a fixed choice classifier to a sound file"
    )
    listen.add_argument("file", type=Path)
    sound = commands.add_parser("fit-audio", help="Fit a specialist to labeled audio examples")
    sound.add_argument("--train", type=Path, required=True)
    method = sound.add_mutually_exclusive_group(required=True)
    method.add_argument("--calibration", type=Path)
    method.add_argument(
        "--sound-model",
        choices=tuple(MODELS),
        help="Fit a frozen ONNX sound model using training rows with a fold field",
    )
    method.add_argument(
        "--select-depth",
        action="store_true",
        help="Choose a depth and calibrate from training rows with a fold field",
    )
    sound.add_argument("--output", type=Path, required=True)
    sound.add_argument(
        "--label-groups",
        type=Path,
        help="JSON mapping group names to disjoint Perch output indices (at least three per group)",
    )
    sound.add_argument(
        "--noise-augment",
        action="store_true",
        help="Add a noisy copy of each training clip at 5–25 dB SNR",
    )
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
        sub.add_argument("--esc-fold", type=int, choices=range(1, 6), default=1)
        sub.add_argument("--limit", type=int, help="Evenly sample this many requests per suite")
        sub.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    parser.set_defaults(backend="auto", head=None, audio_head=None, balance_choices=False)
    for sub in (decide, serve, train, test, bench, check, listen, sound):
        sub.add_argument("--device", choices=["auto", "cpu", "cuda", "mps", "xpu"], default="auto")
        source = sub.add_mutually_exclusive_group()
        source.add_argument("--model", help="Hugging Face model ID or checkpoint directory")
        source.add_argument("--model-path", type=Path, help="Local checkpoint directory")
        if sub is check:
            source.add_argument("--server-port", type=int, help="Use a running MMev on 127.0.0.1")
        sub.add_argument("--revision", help="Hub commit SHA, branch or tag")
        sub.add_argument("--offline", action="store_true", help="Load model files from disk only")
        if sub is not sound:
            heads = sub.add_mutually_exclusive_group(required=sub is listen)
            if sub is not train:
                heads.add_argument(
                    "--audio-head",
                    type=Path,
                    help="Audio specialist .safetensors",
                )
            if sub is not listen:
                sub.add_argument(
                    "--backend", choices=["auto", "gemma", "transformers"], default="auto"
                )
                heads.add_argument("--head", type=Path, help="Fitted MMev .safetensors file")
                if sub is not train:
                    sub.add_argument(
                        "--balance-choices",
                        action="store_true",
                        help="Average over cyclic choice orders",
                    )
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
                    or args.audio_head
                    or args.balance_choices
                    or args.offline
                    or args.revision
                    or args.backend != "auto"
                    or args.device != "auto"
                ):
                    parser.error("--server-port uses the server's model settings")
                return run_audit(args, LocalServer(args.server_port))
        if args.command in ("serve", "playground"):
            try:
                import uvicorn

                from .server import create_app
            except ImportError:
                parser.error("Install the serve extra to start the server")
            if args.command == "playground":
                from .local_playground import browser_app

                with browser_app(
                    args.cache, offline=args.offline, model_path=args.model_path
                ) as app:
                    uvicorn.run(app, host="127.0.0.1", port=args.port)
                return
        settings = dict(
            device=args.device,
            model_path=args.model_path,
            revision=args.revision,
            offline=args.offline,
        )
        if args.audio_head or args.command == "fit-audio":
            if args.balance_choices or args.backend != "auto":
                parser.error("Audio specialists have no letter options or language backend")
            if args.command == "fit-audio":
                if args.label_groups and args.sound_model != "perch":
                    parser.error("--label-groups requires --sound-model perch")
                if args.select_depth or args.sound_model:
                    if args.noise_augment:
                        parser.error("--noise-augment requires the separate --calibration split")
                    if args.sound_model:
                        if args.model or args.revision or args.device not in ("auto", "cpu"):
                            parser.error(
                                "--sound-model uses pinned CPU weights. Use --model-path for a local copy."
                            )
                        groups = None
                        if args.label_groups:
                            groups = json.loads(args.label_groups.read_bytes())
                            if not isinstance(groups, dict):
                                parser.error("--label-groups must contain a JSON object")
                        encoder = SoundEncoder(
                            args.sound_model,
                            model_path=args.model_path,
                            offline=args.offline,
                            groups=groups,
                        )
                        plan = fit_sound(encoder, folded_audio(args.train))
                    else:
                        plan = fit_audio(folded_audio(args.train), model=args.model, **settings)
                    plan.selected.save(args.output)
                    print(json.dumps(plan.report(), indent=2))
                    return
                encoder = GemmaAudioEncoder(args.model, **settings)
                model = Specialist.fit(
                    encoder,
                    dataset(args.train),
                    dataset(args.calibration),
                    augment=noise_augmentation() if args.noise_augment else None,
                )
                model.save(args.output)
                print(json.dumps(model.info(), indent=2))
                return
            model = load_audio(args.audio_head, model=args.model, **settings)
        else:
            model = MMev(
                args.model,
                head=args.head,
                backend=args.backend,
                balance_choices=args.balance_choices,
                **settings,
            )
        if args.command == "serve":
            uvicorn.run(create_app(model), host="127.0.0.1", port=args.port)
        elif args.command == "decide":
            print(model.predict(request).model_dump_json(indent=2))
        elif args.command == "classify-audio":
            print(model.classify(media(args.file)).model_dump_json(indent=2))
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
                    model,
                    benchmark(suite, args.cache, args.limit, esc_fold=args.esc_fold),
                    progress=progress,
                )
                print(
                    json.dumps(
                        {
                            "suite": suite,
                            "backbone": model.model_id,
                            "revision": model.revision,
                            "backend": model.backend,
                            "device": str(model.device),
                            "fitted_head": bool(args.head or args.audio_head),
                            "temperature": model.info()["temperature"],
                            "balance_choices": args.balance_choices,
                            "esc_fold": args.esc_fold if suite == "esc10" else None,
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
