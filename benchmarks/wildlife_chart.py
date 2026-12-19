"""Render the wildlife comparison from the published report using the standard library."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1] / "results/wildlife"
INK, MUTED, RULE = "#191e20", "#535e64", "#dce1e3"
EMBEDDING, GROUPED = "#1b527b", "#c53d11"


def render(report):
    results = report["test"]
    methods = results["methods"]
    base, main = methods["embedding222"], methods["grouped222"]
    delta = results["grouped222_minus"]["embedding222"]
    lo, hi = delta["delta_ci95"]
    gain = 100 * (main["accuracy"] - base["accuracy"])
    title = "Wildlife accuracy with grouped species scores"
    desc = (
        f"On {main['questions']} recordings, classifiers trained on 222 clips reached "
        f"{main['accuracy']:.1%} using grouped Perch scores and {base['accuracy']:.1%} "
        f"using embeddings. The paired gain was {gain:+.1f} percentage points, "
        f"with a 95% bootstrap interval of {lo * 100:+.1f} to {hi * 100:+.1f} points."
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="660" '
        'viewBox="0 0 1100 660" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title>',
        f'<desc id="desc">{desc}</desc>',
        '<rect width="1100" height="660" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, label, size=17, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(label)}</text>'
        )

    def line(x1, y1, x2, y2, color=RULE, width=1):
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{width}"/>'
        )

    def position(rate):
        return round(336 + 350 * (rate - 0.5) / 0.5, 2)

    def marker(x, y, color):
        if color == EMBEDDING:
            svg.append(f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" fill="{color}"/>')
        else:
            svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}"/>')

    def grid(y, bottom):
        for pct in range(50, 101, 10):
            x = position(pct / 100)
            text(x, y, f"{pct}%", 14, MUTED, 400, "middle")
            line(x, y + 12, x, bottom)

    text(36, 48, title, 32, INK, 700)
    text(1064, 47, "MMev   /   Audio", 16, MUTED, 600, "end")
    text(
        36,
        83,
        f"All classifiers heard the same {main['questions']} iNaturalist recordings. "
        "Each clip lasts five seconds and comes from a new observer.",
        17,
        MUTED,
    )
    line(36, 108, 1064, 108, INK)
    text(36, 141, "Perch 2.0 features", 16, MUTED, 600)
    text(283, 141, "Training", 16, MUTED, 600, "end")
    grid(141, 336)
    for x, label in ((834, "Correct"), (960, "Accuracy"), (1064, "Brier ↓")):
        text(x, 141, label, 16, MUTED, 600, "end")

    for i, key in enumerate(("embedding222", "grouped222", "embedding42", "grouped42")):
        row = methods[key]
        size = report["fits"][key]["examples"]
        grouped = key.startswith("grouped")
        label, color = ("Grouped scores", GROUPED) if grouped else ("Embedding", EMBEDDING)
        y = (174, 217, 271, 314)[i]
        if i == 2:
            line(36, 244, 1064, 244)
        text(36, y + 6, label, 18, color, 600)
        text(283, y + 6, str(size), 18, INK, 400, "end")
        left, right = (position(v) for v in row["ci95"])
        line(left, y, right, y, color, 2)
        for x in (left, right):
            line(x, y - 5, x, y + 5, color, 2)
        marker(position(row["accuracy"]), y, color)
        text(834, y + 6, f"{row['correct']} / {row['questions']}", 18, INK, 400, "end")
        text(960, y + 6, f"{row['accuracy']:.1%}", 19, color, 700, "end")
        text(1064, y + 6, f"{row['brier']:.3f}", 18, INK, 400, "end")

    text(
        36,
        364,
        "Whiskers show 95% observer bootstrap intervals. Lower Brier scores mean better probability estimates.",
        16,
        MUTED,
    )
    line(36, 387, 1064, 387, INK)
    text(36, 422, "By animal group", 22, INK, 700)
    text(246, 421, "Both classifiers trained on 222 recordings", 16, MUTED)
    text(36, 460, "Observation label", 16, MUTED, 600)
    grid(460, 590)
    text(834, 460, "Embedding", 16, EMBEDDING, 600, "end")
    text(960, 460, "Grouped", 16, GROUPED, 600, "end")
    text(1064, 460, "Gain", 16, MUTED, 600, "end")
    for i, group in enumerate(("Amphibian", "Bird", "Insect")):
        y = 490 + 40 * i
        n = sum(main["confusion"][group].values())
        a, b = (m["confusion"][group][group] for m in (base, main))
        x1, x2 = position(a / n), position(b / n)
        text(36, y + 6, group, 18)
        line(x1, y, x2, y, "#a9b3b8", 3)
        marker(x1, y, EMBEDDING)
        marker(x2, y, GROUPED)
        text(834, y + 6, f"{a} / {n}", 18, EMBEDDING, 600, "end")
        text(960, y + 6, f"{b} / {n}", 18, GROUPED, 600, "end")
        text(1064, y + 6, f"{100 * (b - a) / n:+.0f} pts", 18, INK, 600, "end")

    line(36, 603, 1064, 603, INK)
    text(36, 637, f"{gain:+.1f} percentage points", 20, INK, 700)
    text(299, 637, f"Paired 95% interval {lo * 100:+.1f} to {hi * 100:+.1f} points", 17, MUTED)
    text(
        1064,
        637,
        f"{delta['fixed']} errors corrected, {delta['broken']} new errors",
        17,
        INK,
        600,
        "end",
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "report.json")
    parser.add_argument("--out", type=Path, default=ROOT / "accuracy.svg")
    args = parser.parse_args()
    args.out.write_text(render(json.loads(args.report.read_bytes())), encoding="utf-8")
