"""Draw the matched comparison from the two public reports, without model dependencies."""

import argparse
import json
from html import escape
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[1] / "results/zero-shot"
PANELS = [
    ("inat-2026-10", "iNaturalist · photos"),
    ("iNaturalist audio", "iNaturalist · audio"),
    ("Commons · video", "Commons · silent video"),
    ("arXiv · PDF", "arXiv · PDF image"),
    ("arXiv · text", "arXiv · plain text"),
    ("USGS · CSV", "USGS · CSV"),
    ("USGS · JSON", "USGS · JSON"),
    ("USGS · PNG + JSON", "USGS · chart + JSON"),
    ("cifar10", "CIFAR-10 · images"),
    ("FSDD", "FSDD · spoken digits"),
    ("UCF101", "UCF101 · actions"),
]
INK, MUTED, DIRECT, ROTATED = "#191e20", "#505b61", "#164c75", "#c53d11"


def render(report, october):
    if any(report[k] != october[k] for k in ("checkpoint", "weights_sha256", "revision")):
        raise ValueError("Runs must use the same model")
    scores = {k: v for p in report["panels"].values() for k, v in p["sources"].items()}
    if scores.keys() != {k for k, _ in PANELS}:
        raise ValueError("Expected the complete set of sources")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="904" viewBox="0 0 1120 904" role="img" aria-labelledby="title desc">',
        '<title id="title">MMev accuracy by source on matching inputs</title>',
        '<desc id="desc">Direct and order-averaged predictions with group bootstrap intervals. The separate October test compares joint and per-file readings. Counts and methods follow in the report.</desc>',
        '<rect width="1120" height="904" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, string, size=17, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(string)}</text>'
        )

    def line(x, y, x2, y2, color="#dfe4e5", width=1):
        svg.append(
            f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{color}" stroke-width="{width}" />'
        )

    def dot(x, y, color):
        svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}" />')

    def pos(p):
        return round(334 + 484 * p, 2)

    text(36, 45, "How well does MMev handle new files?", 31, INK, 700)
    text(1084, 43, "MMev   /   Gemma 4 E2B IT", 16, MUTED, 600, "end")
    text(
        36,
        78,
        "Top-choice accuracy on the same inputs. No task training or calibration.",
        18,
        MUTED,
    )
    line(36, 98, 1084, 98, INK)
    dot(42, 126, DIRECT)
    text(56, 132, "Direct", 16, DIRECT, 600)
    dot(159, 126, ROTATED)
    text(173, 132, "Average over option positions", 16, ROTATED, 600)
    line(441, 126, 478, 126, MUTED, 2)
    text(490, 132, "95% group bootstrap interval", 16, MUTED)
    line(784, 117, 784, 135, "#737e82", 2)
    text(797, 132, "Uniform guessing", 16, MUTED)
    text(36, 174, "Dated after model release", 16, INK, 700)
    for x, label, color in [
        (287, "N", MUTED),
        (944, "Direct", DIRECT),
        (1084, "Averaged", ROTATED),
    ]:
        text(x, 174, label, 16, color, 600, "end")
    for mark in range(0, 101, 25):
        x = pos(mark / 100)
        text(x, 174, f"{mark}%", 14, MUTED, 400, "middle")
        line(x, 185, x, 548)
        line(x, 601, x, 735)
    for i, (key, name) in enumerate(PANELS):
        if i == 8:
            line(36, 556, 1084, 556)
            text(36, 586, "Older test subsets", 16, INK, 700)
            text(334, 586, "Base-model exposure unknown", 15, MUTED)
        y = 207 + i * 46 + (48 if i >= 8 else 0)
        row = scores[key]
        n = row["direct"]["questions"]
        if n != row["balanced"]["questions"]:
            raise ValueError("Mismatched question counts")
        text(36, y + 6, name, 18)
        text(287, y + 6, str(n), 17, MUTED, 400, "end")
        line(334, y, 818, y, "#edf0f1")
        x = pos(row["uniform_accuracy"])
        line(x, y - 13, x, y + 13, "#737e82", 2)
        for k, offset, col, color in [("direct", -6, 944, DIRECT), ("balanced", 6, 1084, ROTATED)]:
            score = row[k]
            lo, hi = score["ci95"]
            line(pos(lo), y + offset, pos(hi), y + offset, color, 2)
            dot(pos(score["accuracy"]), y + offset, color)
            text(col, y + 6, f"{score['accuracy']:.1%}", 18, color, 600, "end")
    line(36, 746, 1084, 746, INK)
    text(
        36,
        779,
        "October follow-up   /   Do the chart and JSON record agree on hemisphere?",
        20,
        INK,
        700,
    )
    for k, x, caption in [
        ("direct", 36, "one joint pass"),
        ("per_file", 560, "two separate readings"),
    ]:
        r = october[k]
        text(x, 825, f"{r['correct']} / {r['questions']}", 30, DIRECT, 700)
        text(x + 171, 823, caption, 19)
    text(
        36,
        862,
        f"{october['groups']} groups of four pairs. The separate method asks for each latitude’s sign and compares the answers.",
        16,
        MUTED,
    )
    text(
        36,
        886,
        "The September rows reuse events across formats. The two arXiv rows share papers. Each row stands on its own.",
        16,
        MUTED,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=PUBLIC)
    root = parser.parse_args().dir
    chart = render(
        *(json.loads((root / name).read_text()) for name in ["report.json", "october.json"])
    )
    (root / "accuracy.svg").write_text(chart)


if __name__ == "__main__":
    main()
