"""Compare the deployed browser package with local readouts on public test inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from playwright.sync_api import sync_playwright
from text_depth import DATA, SEED, predict, read

from mmev import BertTextEncoder, Specialist

RUN = """
async ([task,texts])=>{
    const m=await import('./browser.js');
    const results=[];
    for (const text of texts) {
        results.push({tokens:m.tokens(text).ids,result:await m.predict(task,text,true,()=>{})});
    }
    return results;
}
"""


def check(name, page, args):
    rows = read(name, args.cache, True)
    probe = [rows[i] for i in np.random.default_rng(SEED).choice(len(rows), 100, replace=False)]
    texts = [x for x, _ in probe]
    result = page.evaluate(RUN, [name, texts])
    current = {}
    for k in ["selected", "full"]:
        depth = (
            12 if k == "full" else json.loads((args.source / f"{name}.json").read_text())["layers"]
        )
        path = args.source / (name + ("-full" if k == "full" else "") + ".safetensors")
        encoder = BertTextEncoder(model_path=args.model_path, device="cpu", layers=depth)
        model = Specialist.load(encoder, path)
        labels = list(model.question.criteria)
        y, _ = predict(model, probe)
        answers = [
            r["result"]["full"] if k == "full" else r["result"]["answers"][name] for r in result
        ]
        z = np.array([[a["probabilities"][label] for label in labels] for a in answers])
        current[k] = dict(
            agreements=int((z.argmax(1) == y.argmax(1)).sum()),
            max_probability_error=float(abs(z - y).max()),
            mean_probability_error=float(abs(z - y).mean()),
        )
        ids = encoder.tokenizer(texts, max_length=256, truncation=True)["input_ids"]
        current["token_matches"] = sum(
            list(x) == r["tokens"] for r, x in zip(result, ids, strict=True)
        )
        if (
            current["token_matches"] != 100
            or current[k]["agreements"] != 100
            or not np.allclose(z, y, atol=1e-4)
        ):
            raise ValueError(f"{name} {k} failed parity checks: {current}")
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/text"))
    parser.add_argument("--url", default="https://codelikeabhi.github.io/MMev/")
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.goto(args.url, wait_until="networkidle", timeout=90000)
        receipt = {name: check(name, page, args) for name in DATA}
        browser.close()
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
