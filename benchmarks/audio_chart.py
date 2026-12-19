"""Render first and confirmation panels using only the public audio transfer report."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/audio-transfer"


def render(data):
    ink, muted, first, second = "#191e20", "#535e64", "#1b527b", "#c53d11"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="872" viewBox="0 0 1100 872" role="img" aria-labelledby="title desc">',
        '<title id="title">Does audio accuracy hold up on new recordings?</title>',
        '<desc id="desc">Same methods on two disjoint test panels per task, with 95% group bootstrap intervals. Full counts follow in the report.</desc>',
        '<rect width="1100" height="872" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=17, color=ink, w=400, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{s}</text>'
        )

    def line(x, y, x2, y2, color="#dce1e3", width=1):
        lines.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def dot(x, y, color):
        lines.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{color}"/>')

    def pos(v):
        return round(333 + 442 * v, 1)

    text(36, 46, "Does audio accuracy hold up on new recordings?", 31, ink, 700)
    text(1064, 45, "MMev   /   Audio", 16, muted, 600, "end")
    dot(43, 84, first)
    text(56, 90, "First panel", 16, first, 600)
    dot(208, 84, second)
    text(221, 90, "Confirmation panel", 16, second, 600)
    line(430, 84, 468, 84, muted, 2)
    text(480, 90, "95% group bootstrap interval", 16, muted)
    line(802, 74, 802, 94, muted, 2)
    text(817, 90, "Uniform guessing", 16, muted)
    for i, (task, heading, description) in enumerate(
        [
            (
                "wildlife",
                "Wildlife   /   iNaturalist",
                "Three animal groups. Specialists trained on 42 earlier recordings. One clip per observer.",
            ),
            (
                "digits",
                "Spoken digits   /   AudioMNIST",
                "Ten digits. Specialists trained on 300 FSDD clips. The two panels use 20 and 40 distinct speakers.",
            ),
        ]
    ):
        y = 114 + 392 * i
        line(36, y, 1064, y, ink)
        text(36, y + 34, heading, 22, ink, 700)
        text(36, y + 61, description, 16, muted)
        panel = data["tasks"][task]
        depth = panel["selected"]["audio_layers"]
        methods = [
            ("direct", "Gemma · direct"),
            ("balanced", "Gemma · option averaging"),
            ("three", "Gemma · 3 layers"),
            ("full", "Gemma · 12 layers"),
            ("selected", f"Gemma · selected {depth} layers"),
        ]
        if not i:
            methods.extend([("yamnet", "YAMNet"), ("perch", "Perch 2.0")])
        text(36, y + 92, "Method", 16, muted, 600)
        text(902, y + 92, "First", 16, first, 600, "end")
        text(1064, y + 92, "Confirmation", 16, second, 600, "end")
        for mark in range(0, 101, 25):
            x = pos(mark / 100)
            line(x, y + 102, x, y + 102 + 38 * len(methods))
            text(x, y + 92, f"{mark}%", 14, muted, 400, "middle")
        for j, (key, label) in enumerate(methods):
            cy = y + 122 + 38 * j
            if j == 2:
                line(36, cy - 19, 1064, cy - 19)
            text(36, cy + 6, label, 17)
            x = pos(1 / (10 if i else 3))
            line(x, cy - 12, x, cy + 12, "#768186", 2)
            for split, offset, col, color in [
                ("test", -6, 902, first),
                ("confirmation", 6, 1064, second),
            ]:
                row = panel[split]["methods"][key]
                lo, hi = row["ci95"]
                line(pos(lo), cy + offset, pos(hi), cy + offset, color, 2)
                dot(pos(row["accuracy"]), cy + offset, color)
                text(col, cy + 6, f"{row['correct']} / {row['questions']}", 17, color, 600, "end")
    line(36, 820, 1064, 820, ink)
    text(
        36,
        851,
        "The first two rows per task use no task training. All remaining methods fit a classifier on the same labeled clips.",
        16,
        muted,
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "accuracy.svg").write_text(render(json.loads((ROOT / "report.json").read_text())))
