"""Plot paired accuracy changes in percentage points, including intervals across zero."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def chart(folder):
    def read(name):
        return json.loads((folder / f"{name}.json").read_bytes())

    fresh = read("documents")
    previous = read("previous")
    if fresh["heads"] != previous["heads"] or fresh["backbone"] != previous["backbone"]:
        raise ValueError("Expected the same two checkpoints")
    core = read("confirmation")
    if (
        core["heads"][0] != fresh["heads"][0]
        or core["backbone"] != fresh["backbone"]
        or core["heads"][1] == fresh["heads"][1]
    ):
        raise ValueError("Expected a separate Core comparison on the same backbone")
    panels = [
        ("New landscape PDFs", fresh["all_documents"]),
        ("Earlier test PDFs", previous["audit"]),
        ("Earlier development PDFs", previous["transfer"]),
    ]
    tasks = [
        ("All 280 files", core["all_documents"]),
        ("Question type", core["sources"]["pdf-trec"]),
        ("Review sentiment", core["sources"]["pdf-sst5"]),
        ("News topic and checks", core["sources"]["pdf-agnews"]),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="614" viewBox="0 0 1080 614" role="img" aria-labelledby="title desc">',
        '<title id="title">MMev v4 compared with v3 Core on rendered documents</title>',
        '<desc id="desc">Paired changes in percentage points. The first four rows report v4 Core on a separate confirmation set. The last three panels informed selection.</desc>',
        '<rect width="1080" height="614" fill="#fafaf8"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#181c21">',
    ]

    def text(x, y, value, size=17, bold=False, anchor="start", color="#181c21"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
        )

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    gray = "#585e63"
    text(32, 48, "Where v4 Core improves document decisions", 30, True)
    text(
        32,
        80,
        "Core keeps the question-type classifier. Bars show paired 95% intervals for each change in accuracy.",
        18,
        color=gray,
    )
    text(32, 126, "Confirmation set", 17, True)
    for x, label in [(338, "v3 Core"), (448, "v4 Core"), (1004, "Change")]:
        text(x, 126, label, 16, True, "middle")

    def scale(value):
        return 666 + 15 * value

    for tick in [-10, -5, 0, 5, 10, 15]:
        x = scale(tick)
        text(x, 126, "0" if not tick else f"{tick:+}", 15, anchor="middle", color=gray)
        for y, z in ((142, 342), (395, 545)):
            line(x, y, x, z, "#858a8e" if tick == 0 else "#dedfdc")
    for y, panel in [(165, tasks), (418, panels)]:
        for i, (title, row) in enumerate(panel):
            cy = y + 51 * i
            a, b = row["baseline"], row["fitted"]
            n = a["questions"]
            if b["questions"] != n:
                raise ValueError("Mismatched decisions")
            diff = 100 * (b["correct"] - a["correct"]) / n
            color = "#b33b16" if diff else gray
            text(32, cy + 6, title)
            for x, p in ((338, a), (448, b)):
                text(x, cy + 6, f"{p['correct']}/{n}", 17, False, "middle")
            low, high = (scale(100 * v) for v in row["accuracy_change_95"])
            line(low, cy, high, cy, "#193553", 3)
            for x in [low, high]:
                line(x, cy - 5, x, cy + 5, "#193553", 2)
            svg.append(
                f'<circle cx="{scale(diff)}" cy="{cy}" r="7" fill="{color}" stroke="#fafaf8" stroke-width="2"/>'
            )
            text(
                1004, cy + 6, (f"{diff:+.1f}" if diff else "0.0") + " pp", 17, True, "middle", color
            )
    line(32, 353, 1048, 353, "#cfd0ce")
    text(32, 380, "Selection panels", 17, True)
    text(338, 380, "v3 Core", 16, True, "middle")
    text(448, 380, "Full v4", 16, True, "middle")
    text(
        32,
        585,
        "Full v4 also used the sentiment classifier. Changes are measured in percentage points (pp).",
        16,
        color=gray,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (args.directory / "documents.svg").write_text(chart(args.directory), encoding="utf-8")
