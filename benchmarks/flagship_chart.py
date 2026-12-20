"""Render the public, aggregate-only summary from a paired flagship audit report."""

import argparse
import json
from pathlib import Path

ROWS = [
    ("primary", "All primary decisions"),
    ("wildlife-audit", "Wildlife audio"),
    ("UCF101", "Video actions"),
    ("cifar10", "Images"),
    ("text", "Text decisions"),
    ("real-pdf", "Treasury PDFs"),
    ("documents", "Rendered text as PDF"),
    ("mixed-receipts", "Reservation + transfer"),
]


def summary(report):
    panel = report["audit"]
    old = panel["v1_comparison"]
    result = dict(
        ledger=report["ledger"],
        head_sha256=report["model"]["head_sha256"],
        v1_file_sha256=report["v1_sha256"],
        v2_file_sha256=report["model"]["revision"],
        criteria=report["criteria"],
        requests=panel["requests"],
        questions=panel["questions"],
    )
    if "serving" in report:
        result["serving"] = report["serving"]
    for name, group in (("original_vs_v2", panel), ("v1_vs_v2", old)):
        result[name] = {k: group[k] for k in ["primary", "documents", "text", "sources"]}
    result["by_question"] = panel["by_question"]
    return result


def figure(stats):
    palette = ["#8b9197", "#162c45", "#bc3b13"]
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="620" viewBox="0 0 1000 620" role="img" aria-labelledby="title desc">',
        '<title id="title">MMev v2 accuracy on new evidence</title>',
        '<desc id="desc">Paired results for the original projection and MMev v1 and v2. The companion table lists counts and intervals.</desc>',
        '<rect width="1000" height="620" fill="#fafaf8"/>',
        '<g font-family="Arial,Helvetica,sans-serif" fill="#181c21">',
    ]

    def label(x, y, value, size=16, anchor="start", color="#202327", weight=400):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" fill="{color}" font-weight="{weight}">{value}</text>'
        )

    label(34, 45, "MMev on new evidence", 28, weight=700)
    label(
        34,
        75,
        "Same inputs, questions and Gemma 4 E2B backbone. No spoken digits in this audit.",
        17,
    )
    for x, name, c in zip([788, 872, 959], ["Original", "v1", "v2"], palette, strict=True):
        label(x, 119, name, 15, "end", c if name != "Original" else "#585e64", 600)
    label(34, 119, "Source", 15, weight=600)
    label(261, 119, "Decisions", 15, "end", weight=600)
    for pct in range(0, 101, 25):
        x = 303 + pct * 3.85
        label(x, 119, f"{pct}%", 14, "middle", "#50535a")
        lines.append(f'<path d="M{x} 132V414 M{x} 462V548" stroke="#e0e1df"/>')
    for j, (key, title) in enumerate(ROWS):
        y = 158 + j * 47 + (36 if j >= 6 else 0)
        if j == 6:
            label(34, 444, "Separate stress tests", 16, weight=600)
        a = stats["original_vs_v2"]
        b = stats["v1_vs_v2"]
        pair = a.get(key, a["sources"].get(key))
        v1 = b.get(key, b["sources"].get(key))["baseline"]
        scores = [pair["baseline"], v1, pair["fitted"]]
        label(34, y + 5, title, 16, weight=600 if not j else 400)
        label(261, y + 5, f"{v1['questions']:,}", 15, "end", "#50535a")
        points = [303 + r["accuracy"] * 385 for r in scores]
        lines.append(
            f'<path d="M{points[0]} {y - 8}L{points[1]} {y}L{points[2]} {y + 8}" stroke="#c9cacc" stroke-width="2" fill="none"/>'
        )
        for i, (score, c, x, tx) in enumerate(
            zip(scores, palette, points, [788, 872, 959], strict=True)
        ):
            lines.append(
                f'<circle cx="{x:.1f}" cy="{y - 8 + 8 * i}" r="4.6" stroke="#fafaf8" fill="{c}"/>'
            )
            label(
                tx,
                y + 5,
                f"{score['accuracy']:.1%}",
                16,
                "end",
                c if i else "#585e64",
                600 if i == 2 else 400,
            )
    primary = stats["v1_vs_v2"]["primary"]
    lo, hi = primary["accuracy_change_95"]
    label(
        34,
        579,
        f"The primary comparison includes {primary['groups']:,} groups. The paired 95% interval for v2 minus v1 is {lo * 100:+.1f} to {hi * 100:+.1f} points.",
        15,
    )
    a, b = (stats["by_question"]["real-pdf/" + k]["fitted"] for k in ("classify", "verify"))
    label(
        34,
        601,
        f"On Treasury reports v2 scored {a['correct']}/{a['questions']} on security type and {b['correct']}/{b['questions']} on percentage comparison.",
        15,
    )
    lines.append("</g></svg>")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = summary(json.loads(args.report.read_text(encoding="utf-8")))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audit.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output / "accuracy.svg").write_text(figure(data), encoding="utf-8")
