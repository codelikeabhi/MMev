import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mmev import Choice, DecisionRequest, MMev, Noul, Score, Text, compare_files, media
from mmev.media import FORMATS, TEXT_FORMATS
from mmev.packing import options
from mmev.server import create_app

SAMPLES = Path(__file__).parents[1] / "mmev/playground/samples"
QUESTIONS = {
    "color": Choice(instructions="Color?", criteria={"red": None, "blue": None}),
    "red": Noul(instructions="Red?"),
    "scale": Score(instructions="How red?", criteria=["little", "very"]),
}


def test_compare_files_keeps_evidence_separate():
    seen = []

    def score(parts, q):
        seen.append(parts)
        first, second = options(q)
        return {first: 0, second: math.log(3) if parts == ["red"] else -math.log(3)}

    engine = MMev.from_scorer("custom", score)
    req = DecisionRequest(input=[Text(text="red"), Text(text="blue")], questions=QUESTIONS)
    comparison = compare_files(engine, req)
    assert seen == [["red"]] * 3 + [["blue"]] * 3
    assert comparison.agreement["red"].winners == ["true", "false"]
    assert comparison.agreement["color"].winners == ["red", "blue"]
    assert comparison.agreement["scale"].winners == ["1", "0"]
    for item in comparison.agreement.values():
        assert item.overlap == pytest.approx(0.375)
        assert not item.unanimous
    client = TestClient(create_app(engine))
    assert client.post("/v1/compare", json=req.model_dump()).json() == comparison.model_dump()
    assert client.post("/v1/compare", json={**req.model_dump(), "input": "x"}).status_code == 422
    three = req.model_copy(update={"input": [Text(text="red")] * 3})
    matching = compare_files(engine, three).agreement["color"]
    assert matching.unanimous and matching.overlap == pytest.approx(0.75**3 + 0.25**3)


def test_rotation_changes_only_one_choice(model, monkeypatch):
    client = TestClient(create_app(model))
    req = DecisionRequest(input="red", questions=QUESTIONS)
    seen = []
    predict = model.predict

    def capture(view):
        seen.append(view)
        return predict(view)

    monkeypatch.setattr(model, "predict", capture)
    response = client.post("/v1/decisions?rotate=color", json=req.model_dump())
    assert response.status_code == 200
    assert list(seen[0].questions["color"].criteria) == ["red", "blue"]
    assert list(req.questions["color"].criteria) == ["blue", "red"]
    for name in ("scale", "red", "missing"):
        assert client.post(f"/v1/decisions?rotate={name}", json=req.model_dump()).status_code == 422
    assert len(seen) == 1
    assert seen[0].questions["scale"] == req.questions["scale"]


def test_lazy_load_is_explicit_and_once(model):
    calls = []

    def load():
        calls.append(True)
        return model

    client = TestClient(create_app(None, loader=load))
    assert client.get("/v1/models").json() == {"data": [], "can_load": True}
    req = DecisionRequest(input="red", questions=QUESTIONS).model_dump()
    for path in ("decisions", "compare"):
        assert client.post("/v1/" + path, json=req).status_code == 503
    assert client.post("/v1/load").status_code == 403
    assert calls == []
    for _ in range(2):
        response = client.post("/v1/load", headers={"X-MMev-Load": "local"})
        assert response.json() == {"data": [model.info()]}
    assert calls == [True]


def test_sample_requests_and_format_coverage():
    client = TestClient(create_app(None))
    tasks = client.get("/samples/examples.json").json()
    tasks["match"] = client.get("/samples/match.json").json()
    assert len(tasks) == 9
    expected = FORMATS.keys() | TEXT_FORMATS
    assert client.get("/v1/formats").json().keys() == expected
    checked = json.loads((SAMPLES.parents[2] / "results/packed/checks.json").read_text())
    assert checked["extensions"].keys() == expected
    browser = json.loads((SAMPLES.parents[2] / "results/packed/browser.json").read_text())
    assert browser.keys() == expected
    assert all(r["questions"] == 4 and r["preview"] for r in browser.values())
    for task in tasks.values():
        blocks = []
        for name in task["files"]:
            assert client.get("/samples/" + name).content == (SAMPLES / name).read_bytes()
            blocks.append(media(SAMPLES / name))
        DecisionRequest(input=blocks, questions=task["questions"])
    assert client.get("/samples/..%2f..%2fserver.py").status_code == 404


@pytest.mark.parametrize(
    ("filename", "magic"),
    [
        ("invoice.pdf", b"\x89PNG"),
        ("portrait.png", b"\x89PNG"),
        ("recording.wav", b"RIFF"),
        ("clip.mp4", b"\x89PNG"),
    ],
)
def test_local_previews_without_model(filename, magic):
    client = TestClient(create_app(None))
    block = media(SAMPLES / filename).model_dump()
    response = client.post("/v1/preview", json=block)
    assert response.content.startswith(magic)
    assert response.headers["cache-control"] == "no-store"
    if filename == "clip.mp4":
        assert int(response.headers["x-frames"]) > 1
    assert client.post("/v1/preview?page=10", json=block).status_code == 422
    assert client.post("/v1/preview", json={**block, "data": "?"}).status_code == 422
