import math

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from mmev import GemmaAudioEncoder, Specialist, Text
from mmev.audio import statistics
from mmev.evaluation import evaluate, labeled
from mmev.server import create_app
from mmev.specialist import Ridge


class Numbers:
    kind = "text"
    signature = "signed-number-v1"

    def __call__(self, text):
        return np.array([float(text), 1.0])


def examples(*values):
    return [
        labeled(
            {
                "input": str(n),
                "questions": {
                    "sign": {
                        "type": "choice",
                        "instructions": "Sign?",
                        "criteria": {"positive": "above zero", "negative": "below zero"},
                        "label": "positive" if n > 0 else "negative",
                    }
                },
            }
        )
        for n in values
    ]


@pytest.fixture
def specialist():
    return Specialist.fit(Numbers(), examples(-3, -1, 1, 3), examples(2, -2))


def test_specialist_roundtrip_and_http(tmp_path, specialist):
    path = tmp_path / "sign.safetensors"
    specialist.save(path)
    loaded = Specialist.load(Numbers(), path)
    assert loaded.info() == specialist.info()
    assert evaluate(loaded, examples(-5, 5))["accuracy"] == 1
    assert loaded.classify("-10").answers["class"].choice == "negative"
    assert loaded.classify("1").usage is None
    assert "Sign?" not in str(loaded.info())
    with pytest.raises(FileExistsError):
        loaded.save(path)
    other = Numbers()
    other.signature = "v2"
    with pytest.raises(ValueError, match="match"):
        Specialist.load(other, path)
    client = TestClient(create_app(loaded))
    assert client.get("/v1/models").json()["data"] == [loaded.info()]
    discovery = client.get("/v1/models?include_question=true").json()
    assert discovery["data"][0]["question"] == loaded.question.model_dump()
    body = examples(17)[0].request.model_dump()
    assert client.post("/v1/decisions", json=body).json()["answers"]["sign"]["choice"] == "positive"
    body["questions"]["sign"]["instructions"] = "Different task"
    assert client.post("/v1/decisions", json=body).status_code == 422


def test_fixed_schema_and_training_separation(specialist):
    with pytest.raises(ValueError, match="overlap"):
        Specialist.fit(Numbers(), examples(-1, 1), examples(1, -5))
    with pytest.raises(ValueError, match="every class"):
        Specialist.fit(Numbers(), examples(2, 1), examples(-2, -1))
    with pytest.raises(ValueError, match="single"):
        specialist.classify([Text(text="1"), Text(text="-1")])
    with pytest.raises(ValueError, match="finite"):
        specialist.classify("nan")
    with pytest.raises(ValueError, match="both"):
        Specialist.fit(Numbers(), examples(1, -1), [])
    request = examples(3)[0].request
    request.questions["sign"].criteria["positive"] = "below zero"
    with pytest.raises(ValueError, match="trained"):
        specialist.predict(request)


@pytest.mark.parametrize("problem", ["bad_width", "zero_scale", "nan", "bad_temp", "truncated"])
def test_reject_invalid_weights(problem, tmp_path, specialist):
    state = vars(specialist.head).copy()
    meta = specialist._metadata()
    if problem == "zero_scale":
        state["scale"] = torch.zeros(2)
    elif problem == "bad_width":
        state["weight"] = torch.zeros(3, 2)
    elif problem == "bad_temp":
        meta["temperature"] = "nan"
    elif problem == "nan":
        state["weight"][0, 0] = math.nan
    path = tmp_path / "bad"
    save_file(state, path, metadata=meta)
    if problem == "truncated":
        path.write_bytes(path.read_bytes()[:30])
    with pytest.raises(ValueError):
        Specialist.load(Numbers(), path)


def test_ridge_solutions():
    for n, d in ((4, 7), (12, 4)):
        x = torch.randn((n, d), generator=torch.Generator().manual_seed(42), dtype=torch.float64)
        labels = torch.arange(n) % 2
        head = Ridge.fit(x, labels, 2)
        z = torch.nn.functional.normalize((x - x.mean(0)) / x.std(0, unbiased=False))
        expected = torch.linalg.solve(
            z.T @ z + 0.1 * torch.eye(d), z.T @ torch.eye(2, dtype=x.dtype)[labels]
        )
        torch.testing.assert_close(head.weight, expected.float())


def test_pooling_excludes_padding():
    x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [300.0, 200.0]]])
    assert statistics(x, torch.tensor([[1, 1, 0]])).tolist() == [2.0, 3.0, 1.0, 1.0]
    assert statistics(x, torch.tensor([[1, 0, 0]])).tolist() == [1.0, 2.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        statistics(x, torch.zeros(1, 3))


def test_short_audio_path(checkpoint):
    encoder = GemmaAudioEncoder(model_path=checkpoint, layers=1, device="cpu")
    assert len(encoder.tower.layers) == 1
    assert not hasattr(encoder.tower, "language_model")
    feat = encoder(np.zeros(16000, dtype=np.float32))
    assert feat.shape == (64,) and feat.isfinite().all()
    with pytest.raises(ValueError):
        GemmaAudioEncoder(model_path=checkpoint, layers=2, device="cpu")


def test_esc_source_separation():
    from benchmarks.esc10 import check_split

    rows = [{"src_file": str(i), "fold": i % 5 + 1} for i in range(400)]
    assert check_split(rows) == 400
    rows[1]["src_file"] = rows[0]["src_file"]
    with pytest.raises(ValueError, match="crosses folds"):
        check_split(rows)


def test_fold5_cannot_change_fit_or_temperature():
    from benchmarks.esc10 import fit_folds

    gen = torch.Generator().manual_seed(123)
    features = torch.randn((50, 8), generator=gen)
    labels = torch.arange(10).repeat(5)
    folds = torch.arange(1, 6).repeat_interleave(10)
    original, before, _, _ = fit_folds(features, labels, folds)
    features[folds == 5] *= 2000
    labels[folds == 5] = 9
    changed, after, _, _ = fit_folds(features, labels, folds)
    assert before == after
    for name, weight in vars(original).items():
        assert torch.equal(weight, vars(changed)[name])


def test_augmentation_excludes_calibration():
    calls = []

    def transform(part):
        calls.append(part)
        return str(float(part) * 1.1)

    Specialist.fit(Numbers(), examples(-1, 1), examples(-2, 2), augment=transform)
    assert calls == ["-1", "1"]


def test_noise_snr_and_repeatability():
    from mmev.audio import add_white_noise, noise_augmentation

    x = np.full(16000, 0.05, dtype=np.float32)
    noisy = add_white_noise(x, np.random.default_rng(22), 10)
    assert 20 * np.log10(np.linalg.norm(x) / np.linalg.norm(noisy - x)) == pytest.approx(
        10, abs=0.001
    )
    assert np.array_equal(noise_augmentation()(x), noise_augmentation()(x))
    assert not noise_augmentation()(np.zeros_like(x)).any()
