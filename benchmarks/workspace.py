"""Send each supported extension through the full playground on localhost."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from multimodal import SAMPLES, fixtures
from playwright.sync_api import sync_playwright


def check(page, root):
    tasks = json.loads((SAMPLES / "examples.json").read_text())
    page.locator("#run:enabled").wait_for()
    page.locator(".answer").first.wait_for()
    for ext, path, kind in fixtures(root):
        page.locator("#files").set_input_files(path)
        page.locator("#fileList").get_by_text(path.name, exact=True).wait_for()
        page.locator("#run").click()
        page.locator("#run:enabled").wait_for()
        if page.locator("#status.error").count():
            raise ValueError(f"{ext} failed. " + page.locator("#status").inner_text())
        page.wait_for_function("""() => {
            const view = document.querySelector('#preview img,#preview audio,#preview video,#preview pre');
            return view && (view.naturalWidth || view.readyState || view.tagName === 'PRE');
        }""")
        page.locator("#jsonTab").click()
        record = json.loads(page.locator("#out pre").inner_text())
        keys = record["result"]["answers"].keys()
        if record["files"] != [path.name] or keys != tasks[kind]["questions"].keys():
            raise ValueError(f"Wrong file or question preset for {ext}")
        print(ext, kind, len(keys), flush=True)
        yield (
            ext,
            dict(
                preset=kind,
                questions=len(keys),
                preview=page.locator("#preview > :first-child").evaluate("e => e.localName"),
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8009/")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if urlsplit(args.url).hostname not in ("localhost", "127.0.0.1", "::1"):
        parser.error("Use a loopback server")
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page()
        page.set_default_timeout(60000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(args.url)
        report = dict(check(page, Path(tmp)))
        if errors:
            raise RuntimeError(errors)
        browser.close()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
