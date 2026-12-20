"""Render aggregate accuracy from the visual, wildlife and PDF comparisons."""

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def chart(directory):
    def read(name):
        return json.loads((directory / name).read_bytes())

    visual = read("visual.json")
    wildlife = read("wildlife.json")
    numeric = read("percentages.json")["live"]
    if visual["heads"] != wildlife["heads"] or visual["heads"][1] != numeric["head_sha256"]:
        raise ValueError("Checkpoint identities differ across panels")

    def paired(title, data):
        old, new = data["baseline"], data["fitted"]
        if old["questions"] != new["questions"]:
            raise ValueError("Different denominators")
        return title, old["questions"], old["correct"], new["correct"]

    rows = [
        paired("Object recognition", visual["sources"]["cifar10"]),
        paired("Rendered documents", visual["rendered"]),
        (
            "Wildlife • new phrasing",
            wildlife["v3"]["clips"],
            wildlife["v2"]["correct"],
            wildlife["v3"]["correct"],
        ),
    ]
    for label, sources in [
        ("US auction reports", ["fresh_us"]),
        ("UK auction reports", ["uk_conventional", "uk_index_linked"]),
    ]:
        rows.append(
            (
                label,
                *(
                    sum(numeric["sources"][s][k] for s in sources)
                    for k in ("n", "model_correct", "combined_correct")
                ),
            )
        )
    width = 1080
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="533" viewBox="0 0 {width} 533" role="img" aria-labelledby="title desc">',
        '<title id="title">MMev accuracy on separate held-out panels</title>',
        '<desc id="desc">The first three pairs compare v2 and v3. The last two show the effect of enabling exact PDF percentage comparisons with fallback.</desc>',
        '<rect width="100%" height="100%" fill="#fafaf8"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#181c21">',
    ]
    navy, orange = "#193553", "#b33b16"

    def text(x, y, value, size=17, weight=400, anchor="start", color="#181c21"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>'
        )

    text(36, 49, "What changed on the same inputs?", 29, 700)
    text(
        36,
        80,
        "Each row uses different evidence. The two comparisons measure different changes.",
        17,
    )
    for x in range(0, 101, 25):
        col = 335 + 4.35 * x
        text(col, 128, f"{x}%", 14, 400, "middle", "#595a60")
        svg.append(f'<path d="M{col} 146V300 M{col} 365V460" stroke="#dddeda"/>')
    for y, label, first, second in [
        (128, "Checkpoint and runtime", "v2", "v3"),
        (343, "PDF percentages", "v3 alone", "+ Calculator"),
    ]:
        text(36, y, label, 17, 700)
        text(282, y, "n", 15, 500, "end")
        text(894, y, first, 16, 600, "end", navy)
        text(1040, y, second, 16, 600, "end", orange)
    for i, (title, n, base, candidate) in enumerate(rows):
        y = 172 + 51 * i + (59 if i >= 3 else 0)
        text(36, y + 6, title)
        text(282, y + 6, str(n), 16, 400, "end")
        left, right = [335 + 435 * v / n for v in (base, candidate)]
        svg.append(
            f'<path d="M{left} {y - 4} L{right} {y + 4}" stroke="#bfc1c3" stroke-width="3"/>'
        )
        for x, cy, c, end, value in [
            (left, y - 4, navy, 894, base),
            (right, y + 4, orange, 1040, candidate),
        ]:
            svg.append(
                f'<circle cx="{x}" cy="{cy}" r="7.5" fill="{c}" stroke="white" stroke-width="1.5"/>'
            )
            text(end, y + 6, f"{value / n:.2%}", 17, 600, "end", c)
    text(
        36,
        490,
        "Audio uses a fixed three-class vocabulary. The calculator used native PDF text on 74 of 81 reports.",
        16,
    )
    text(
        36,
        515,
        "The remaining seven reports used the model. See the table and grouped intervals below.",
        16,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (args.directory / "transfer.svg").write_text(chart(args.directory), encoding="utf-8")
