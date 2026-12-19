"""Build the README chart from local aggregate metrics and pinned public Kev reports."""

import hashlib
import json
from html import escape
from pathlib import Path
from urllib.request import urlopen

from mmev.benchmarks import KEV_REV, SUITES

BASE = f"https://raw.githubusercontent.com/jaredpalmer/kev/{KEV_REV}"
PANEL = "docs/kev-family-summary.json"
SOURCES = {
    "sciq": "SciQ",
    "qnli": "QNLI",
    "contrastive_authorization": "Authorization",
    "composition_held_and_or": "(A or B) and C",
    "composition_held_or_not": "(A and B) or not C",
    "tweet_offensive": "TweetEval offensive",
    "paws": "PAWS",
    "composition_held_conditional": "If A then not B else C",
    "mmlu": "MMLU · 4-way",
    "contrastive_deadline": "Deadline · 3 levels",
    "emotion": "Emotion · 6-way",
}
TEST_SOURCES = {
    "sciq": "SciQ",
    "qnli": "QNLI",
    "contrastive_authorization": "Authorization",
    "composition_final_combination": "Combined rule",
    "composition_final_exception": "Rule with exception",
    "tweet_offensive": "TweetEval offensive",
    "paws": "PAWS",
    "composition_final_negation": "Negated rule",
    "mmlu": "MMLU · 4-way",
    "contrastive_deadline": "Deadline · 3 levels",
    "emotion": "Emotion · 6-way",
}
RELEASES = {
    "kev-0.8b": "kev-08b-r15",
    "kev-4b": "kev-4b-r10",
    "kev-9b": "kev-9b-r27",
    "kev-27b": "kev-27b-r23",
}
OUTPUT = Path("results/transfer-v4")


def references(download):
    manifest = download("evals/v4/transfer-v4/manifest.json")
    suite = hashlib.sha256(manifest).hexdigest()
    if suite != "31677c2256b406222e7d94ffdc0a02a70ce05746b9efe307876024c4e77291d1":
        raise ValueError("Unexpected transfer-v4 revision")
    panel = json.loads(download(PANEL))
    dev = {**panel["models"], "jev": panel["jev"]}
    for ref in dev.values():
        result = json.loads(download(ref["path"]))
        result = result.get("transfer", result)
        clean = result["clean"]
        tasks = {k: v["acc"] for k, v in result["tasks"].items()}
        if (
            result["suite_sha256"] != suite
            or clean["n"] != 656
            or tasks != ref["tasks"]
            or clean["acc"] != ref["transfer_acc"]
            or clean["brier"] != ref["transfer_brier"]
        ):
            raise ValueError("Reference metrics differ from the plotted suite")
    test = {}
    for key, release in RELEASES.items():
        path = f"runs/release/{release}.json"
        metrics = json.loads(download(path))["candidate"]["locked_transfer"]
        source = f"runs/locked/{release}-ungated/summary.json"
        locked = json.loads(download(source))["suites"]["transfer"]
        tasks = locked["tasks"]
        if (
            metrics["n"] != 656
            or locked["suite_sha256"] != suite
            or locked["clean"]["n"] != metrics["n"]
            or locked["clean"]["acc"] != metrics["acc"]
            or tasks.keys() != TEST_SOURCES.keys()
            or sum(t["n"] for t in tasks.values()) != metrics["n"]
            or sum(round(t["n"] * t["acc"]) for t in tasks.values()) != round(656 * metrics["acc"])
        ):
            raise ValueError(f"Unexpected test coverage or model revision for {key}")
        test[key] = dict(
            path=path,
            **metrics,
            source=source,
            tasks={k: dict(n=v["n"], acc=v["acc"]) for k, v in tasks.items()},
        )
    return dict(revision=KEV_REV, suite=suite, development=dev, test=test)


def draw(ref, gemma, qwen, policy, split):
    test = split == "test"
    suite = "kev-transfer-test" if test else "kev-transfer-dev"
    if split not in ("development", "test") or any(
        r["suite"] != suite or r["sha256"] != SUITES[suite][1] for r in (gemma, qwen, policy)
    ):
        raise ValueError("Mismatched transfer split")
    if policy["baseline"] != qwen["calendar"]:
        raise ValueError("Mismatched policy baseline")
    sources = TEST_SOURCES if test else SOURCES
    labels = ["Gemma", "Qwen", "+ days", "+ rules", "Kev 0.8B", "Kev 4B", "Kev 9B", "Kev 27B"]
    if not test:
        labels.append("Jev")
    local = [gemma["baseline"], qwen["baseline"], qwen["calendar"], policy["candidate"]]
    models = [ref[split][k] for k in RELEASES]
    if not test:
        models.append(ref[split]["jev"])
    width = 808 // len(labels)
    start = 250 + width // 2
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1130 706" width="1130" height="706" role="img" aria-labelledby="title desc">',
        f'<title id="title">MMev and published references on transfer-v4 {split}</title>',
        '<desc id="desc">Accuracy in percent by source on 656 clean cases. The 108 variants are reported separately.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, label, size=15, color="#191919", weight=400, align="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-family="Helvetica,Arial,sans-serif" text-anchor="{align}" font-weight="{weight}" font-size="{size}">{escape(str(label))}</text>'
        )

    def line(y, x=30, end=1100, stroke="#dedede"):
        out.append(f'<path d="M{x} {y}H{end}" stroke="{stroke}"/>')

    text(31, 44, "How well do the decisions transfer?", 33, weight=650)
    text(
        32,
        76,
        f"Transfer-v4   /   {split.title()}   /   Accuracy (%) on the same 656 clean decisions",
        17,
        "#505050",
    )
    text(32, 126, "Source", 15, weight=600)
    text(223, 126, "n", 14, align="end")
    for x, title, c in [
        (254, "MMev · measured here", "#b73b10"),
        (260 + len(local) * width, "Published by Kev", "#414141"),
    ]:
        text(x, 107, title, 13, c, 600)
    for j, title in enumerate(labels):
        text(start + width * j, 135, title, 14, weight=600, align="middle")
    line(149, stroke="#151515")
    for i, key in enumerate([*sources, "clean"]):
        y = 175 + i * 39
        total = key == "clean"
        items = [m["variants"]["clean"] if total else m["tasks"][key] for m in local]
        n = items[0]["questions"]
        if any(x["questions"] != n for x in items):
            raise ValueError("Nonmatching sources")
        scores = [m["accuracy"] for m in items]
        for model in models:
            if test:
                row = model if total else model["tasks"][key]
                if row["n"] != n:
                    raise ValueError("Mismatched test denominator")
                scores.append(row["acc"])
            else:
                scores.append(model["transfer_acc"] if total else model["tasks"][key])
        text(32, y, sources.get(key, "Overall"), 16, weight=650 if total else 400)
        text(223, y, n, 14, "#555555", align="end")
        for j, val in enumerate(scores):
            x = start + width * j
            best = round(n * val) == round(n * max(scores))
            if j < len(local):
                fill = "#ffdecc" if j == len(local) - 1 else "#fff1eb"
                out.append(
                    f'<rect x="{x - (width - 3) // 2}" y="{y - 24}" width="{width - 3}" height="35" fill="{fill}"/>'
                )
            text(
                x,
                y,
                f"{100 * val:.1f}",
                16,
                "#912b09" if j < len(local) else "#151515",
                700 if best or total else 400,
                "middle",
            )
            if best:
                line(y + 5, x - 19, x + 19, "#161616")
        line(y + 13, stroke="#151515" if i >= 10 else "#e3e3e3")
    text(
        32,
        639,
        "Underlines mark the best observed accuracy, including ties. They do not establish statistical significance.",
        14,
        "#474747",
    )
    text(
        32,
        661,
        "Gemma 4 E2B IT  /  Qwen3.5 9B 4-bit  /  + days adds calendar arithmetic to Qwen  /  + rules also interprets translated policies.",
        14,
        "#474747",
    )
    text(
        32,
        683,
        "Kev scores come from its locked test reports. No matched Jev or Google Decisions test results were available."
        if test
        else "Jev and Kev are published runs. No matched Google result was available. See the report for test scores and all 108 variants.",
        14,
        "#474747",
    )
    return "\n".join(out + ["</svg>"]) + "\n"


def main():
    def fetch(path):
        with urlopen(f"{BASE}/{path}", timeout=45) as stream:
            return stream.read()

    ref = references(fetch)

    (OUTPUT / "references.json").write_text(json.dumps(ref, indent=2) + "\n")
    for split, suffix in [("development", "dev"), ("test", "test")]:
        reports = [
            json.loads((OUTPUT / f"{engine}-{suffix}.json").read_text())
            for engine in ("gemma", "qwen", "policy")
        ]
        (OUTPUT / f"{split}.svg").write_text(draw(ref, *reports, split))


if __name__ == "__main__":
    main()
