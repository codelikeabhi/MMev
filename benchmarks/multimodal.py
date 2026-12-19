"""Check packed versus independent inference across every supported file extension."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from mmev import DecisionRequest, MMev, media
from mmev.media import FORMATS, TEXT_FORMATS
from mmev.model import CHECKPOINT
from mmev.ordering import rotations
from mmev.schema import NoulAnswer

SAMPLES = Path(__file__).resolve().parents[1] / "mmev/playground/samples"


def probabilities(answer):
    if isinstance(answer, NoulAnswer):
        return {"No": 1 - answer.noul, "Yes": answer.noul}
    return answer.probabilities


def compare(a, b):
    x, y = probabilities(a), probabilities(b)
    if x.keys() != y.keys() or abs(sum(x.values()) - 1) > 1e-6 or abs(sum(y.values()) - 1) > 1e-6:
        raise ValueError("Mismatched or unnormalized probabilities")
    return {
        "same": max(x, key=x.get) == max(y, key=y.get),
        "max_delta": max(abs(x[k] - y[k]) for k in x),
    }


def measure(model, request):
    calls = []
    hook = model.backbone.register_forward_hook(lambda *args: calls.append(1))
    try:
        packed = model.predict(request)
        if len(calls) != 1:
            raise AssertionError("Expected exactly one packed forward pass")
        single_tokens = 0
        differences = {}
        for name, question in request.questions.items():
            single = model.predict(request.model_copy(update={"questions": {name: question}}))
            single_tokens += single.usage.total_tokens
            differences[name] = compare(packed.answers[name], single.answers[name])
        if len(calls) != 1 + len(differences) or single_tokens <= packed.usage.total_tokens:
            raise AssertionError("Expected one forward per isolated question and repeated context")
    finally:
        hook.remove()
    return packed, dict(
        packed_passes=1,
        separate_passes=len(differences),
        packed_tokens=packed.usage.total_tokens,
        separate_tokens=single_tokens,
        same_winners=sum(d["same"] for d in differences.values()),
        max_delta=max(d["max_delta"] for d in differences.values()),
    )


def examples(model, tasks):
    for name, task in tasks.items():
        blocks = [media(SAMPLES / f) for f in task["files"]]
        request = DecisionRequest(input=blocks, questions=task["questions"])
        packed, stats = measure(model, request)
        key, choice = next(iter(request.questions.items()))
        order = list(rotations(choice))[1]
        new = model.predict(
            request.model_copy(update={"questions": {**request.questions, key: order}})
        )
        stats["rotated_first_choice"] = compare(packed.answers[key], new.answers[key])
        stats["other_questions_max_delta"] = max(
            compare(ans, new.answers[k])["max_delta"]
            for k, ans in packed.answers.items()
            if k != key
        )
        stats["answers"] = packed.model_dump()["answers"]
        if len(blocks) > 1:
            stats["without"] = {}
            for i, filename in enumerate(task["files"]):
                remaining = blocks[:i] + blocks[i + 1 :]
                result = model.predict(request.model_copy(update={"input": remaining}))
                stats["without"][filename] = result.model_dump()["answers"]
        yield name, stats


def fixtures(root):
    from browser_media import encode_cases

    shutil.copyfile(SAMPLES / "portrait.png", root / "chelsea.png")
    shutil.copyfile(SAMPLES / "recording.wav", root / "sample.wav")
    paths = encode_cases(root)
    files = {path.suffix: path for path in paths}
    # Include both kinds of WebM and all extension aliases.
    for ext, alias in {
        ".jpeg": ".jpg",
        ".tif": ".tiff",
        ".aif": ".aiff",
        ".ulaw": ".mulaw",
        ".mpg": ".mpeg",
        ".3gpp": ".3gp",
    }.items():
        files[ext] = files[alias]
    files[".webm"] = root / "cases/cat.webm"
    files[".weba"] = root / "cases/dog.webm"
    files[".md"] = SAMPLES / "message.txt"
    files[".txt"] = SAMPLES / "message.txt"
    files[".csv"] = SAMPLES / "stock.csv"
    files[".json"] = SAMPLES / "payment.json"
    files[".jsonl"] = root / "payment.jsonl"
    files[".jsonl"].write_text(json.dumps(json.loads(files[".json"].read_text())) + "\n")
    files[".pdf"] = SAMPLES / "invoice.pdf"
    if set(files) != FORMATS.keys() | TEXT_FORMATS:
        raise AssertionError("Format coverage changed")
    for ext, path in sorted(files.items()):
        if path.suffix != ext:
            path = Path(shutil.copyfile(path, root / ("alias" + ext)))
        block = media(path)
        kind = {".json": "json", ".jsonl": "json", ".csv": "csv"}.get(ext, block.type)
        yield ext, path, kind


def formats(model, tasks, root):
    for ext, path, kind in fixtures(root):
        block = media(path)
        request = DecisionRequest(input=[block], questions=tasks[kind]["questions"])
        _, stats = measure(model, request)
        yield ext, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    model = MMev(model_path=args.model_path)
    tasks = json.loads((SAMPLES / "examples.json").read_text())
    report = {
        "model": CHECKPOINT if not args.model_path else "local",
        "device": str(model.device),
        "examples": {},
        "extensions": {},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        for key, results in [
            ("examples", examples(model, tasks)),
            ("extensions", formats(model, tasks, Path(tmp))),
        ]:
            for name, stats in results:
                report[key][name] = stats
                print(name, stats["same_winners"], stats["max_delta"], flush=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
