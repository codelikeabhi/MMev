"""Exercise the packaged UI in Chrome, without a model download or a running server."""

from urllib.parse import urlsplit

import pytest
from fastapi.testclient import TestClient

from mmev.local_playground import browser_app

playwright = pytest.importorskip("playwright.sync_api")


MODEL = {
    "id": "Local model",
    "backend": "transformers",
    "device": "cpu",
    "modalities": ["text", "image", "document", "video", "audio"],
}


def check_layout(page):
    for width, height in [
        (320, 640),
        (390, 844),
        (490, 844),
        (620, 860),
        (830, 820),
        (831, 820),
        (900, 700),
        (1024, 768),
        (1440, 1440),
    ]:
        page.set_viewport_size({"width": width, "height": height})
        errors = page.evaluate("""() => {
            const errors = [];
            const box = selector => document.querySelector(selector).getBoundingClientRect();
            const footer = box("footer");
            const workspace = box("#workspace");
            const activity = box("#activity");
            const notice = box("#status");
            const root = document.documentElement;
            if (root.scrollWidth > root.clientWidth) errors.push("horizontal scroll");
            if (Math.abs(footer.bottom + scrollY - root.scrollHeight) > 1 ||
                footer.top < workspace.bottom) errors.push("footer");
            if (innerWidth <= 380 && box("#compact").height &&
                Math.abs(box("#credits").top - box("footer a:last-child").top) > 1)
                errors.push("footer link alignment");
            if ((activity.height && activity.bottom > workspace.top) ||
                (notice.height && notice.bottom > workspace.top)) errors.push("status overlap");
            for (const item of document.querySelectorAll("[data-icon]")) {
                if (item.getClientRects().length) errors.push("unrendered " + item.dataset.icon);
            }
            if (activity.height && activity.bottom > box("header").bottom) errors.push("header overflow");
            const status = box(document.querySelector("#progress").textContent ? "#progress" : "#support");
            const model = box("#manage");
            if (status.height && (Math.abs(status.top - model.top) > .5 ||
                Math.abs(status.bottom - model.bottom) > .5)) errors.push("header alignment");
            for (const item of document.querySelectorAll("#progress, #support, #manage, #composer, #results, #library, .example, .solid")) {
                if (getComputedStyle(item).borderTopLeftRadius !== "0px") errors.push("corner on " + item.id);
            }
            if (document.querySelector("#library").open) {
                if (box("#apply").bottom > box("#library").bottom ||
                    box(".libraryBody").bottom > box(".modelActions").top + 1)
                    errors.push("model controls clipped");
                if ((innerWidth <= 620) !== !!box("#profilePicker").height)
                    errors.push("wrong profile picker");
            }
            if (innerWidth > 830 && box("#review").height) {
                if (Math.abs(box("#composer").bottom - box("#results").bottom) > 1 ||
                    Math.abs(box("#bottom").top - box("#review").top) > 1)
                    errors.push("answer panel alignment");
            }
            for (const item of document.querySelectorAll("button, a, #engine")) {
                if (!item.getClientRects().length) continue;
                for (const svg of item.querySelectorAll("svg.icon")) {
                    if (!svg.parentElement.getClientRects().length) continue;
                    if (!svg.clientWidth || !svg.clientHeight || !svg.querySelector("path").getTotalLength())
                        errors.push("missing icon on " + (item.id || item.textContent));
                }
            }
            for (const row of document.querySelectorAll("nav, .sectionHead, #tabs, .fileActions, footer")) {
                if (row.scrollWidth > row.clientWidth + 1) errors.push("overflow in " + (row.id || row.className || row.tagName));
            }
            return errors;
        }""")
        assert not errors, (width, errors)
        runtime = page.locator("header #support")
        if runtime.is_visible():
            runtime.click()
            details = page.locator("#runtimeInfo")
            details.wait_for()
            box = details.bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width
            assert box["y"] >= runtime.bounding_box()["y"] + runtime.bounding_box()["height"]
            page.keyboard.press("Escape")
            assert not details.is_visible()


def answer_fixture(route):
    questions = route.request.post_data_json["questions"]
    answers = {}
    for name, question in questions.items():
        if question["type"] == "noul":
            answers[name] = {"type": "noul", "noul": 0.9}
        else:
            choices = list(question["criteria"])
            answers[name] = {
                "type": question["type"],
                "probabilities": dict.fromkeys(choices, 1 / len(choices)),
                "score": 1.0,
            }
    route.fulfill(json={"answers": answers})


def test_workspace_layout(tmp_path):
    pending = []
    with (
        browser_app(tmp_path, offline=True) as app,
        TestClient(app, base_url="http://127.0.0.1") as client,
        playwright.sync_playwright() as pw,
    ):
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        page.set_default_timeout(8000)

        def serve(route):
            request = route.request
            url = urlsplit(request.url)
            if url.path == "/v1/decisions":
                pending.append(route)
                return
            response = client.request(
                request.method,
                url.path + "?" + url.query,
                content=request.post_data_buffer,
                headers=request.headers,
            )
            route.fulfill(
                status=response.status_code, headers=response.headers, body=response.content
            )

        page.route("**/*", serve)
        page.goto("http://127.0.0.1/")
        page.locator("#preview img").wait_for()
        page.locator("#addLocal svg").first.wait_for()
        page.evaluate("document.fonts.ready")
        assert page.locator("h1").inner_text() == "Multimodal Decisions"
        assert page.locator("#examples button").all_inner_texts()[:2] == [
            "Mixed Files",
            "File Match",
        ]
        assert page.locator("#credits").inner_text() == "Sources and Licenses"
        page.locator("#credits").click()
        page.locator("#dialog").wait_for()
        assert page.locator("#dialogTitle").inner_text() == "Sources and Licenses"
        page.locator("#close").click()
        check_layout(page)
        page.locator("#manage").click()
        page.locator("#modelList button svg").first.wait_for()
        check_layout(page)
        page.set_viewport_size({"width": 390, "height": 844})
        page.locator("#newProfile").click()
        assert page.locator("#profileName").is_editable()
        page.locator("#profilePicker").select_option(index=0)
        assert not page.locator("#profileName").is_visible()
        page.locator("#dismiss").click()
        page.set_viewport_size({"width": 1280, "height": 800})
        page.route("**/v1/models?*", lambda route: route.fulfill(json={"data": [MODEL]}))
        page.reload()
        page.locator("#run:enabled").wait_for()
        page.locator("#preview img").wait_for()
        assert page.locator("header #hardware").inner_text() == "CPU"
        assert page.locator("header #method").inner_text() == "Transformers"
        page.locator("#limits").click()
        assert "PDF" in page.locator("#dialogBody").inner_text()
        page.locator("#close").click()
        check_layout(page)
        with page.expect_request("**/v1/decisions"):
            page.locator("#run").click()
        page.locator("header #progress", has_text="Running locally…").wait_for()
        page.get_by_text("Evaluating 4 questions", exact=True).wait_for()
        check_layout(page)
        pending[0].fulfill(status=422, json={"detail": "Invalid input " + "x" * 200})
        page.locator("#status.error").wait_for()
        check_layout(page)
        page.route("**/v1/decisions", answer_fixture)
        page.locator("#run").click()
        page.locator(".answer").first.wait_for()
        check_layout(page)
        page.locator(".compareField").click()
        page.locator(".experiments select").wait_for()
        browser.close()
