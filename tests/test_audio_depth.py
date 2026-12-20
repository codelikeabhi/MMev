import json
import sys
import wave
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mmev import cli, fit_audio, load_audio, media
from mmev.audio_depth import _train_depths, folded_audio
from mmev.evaluation import labeled


@pytest.fixture
def records(tmp_path):
    data = []
    for i, freq in enumerate([300, 900, 310, 910]):
        path = tmp_path / f"{i}.wav"
        samples = (20000 * np.sin(2 * np.pi * freq * np.arange(6000) / 16000)).astype("<i2")
        with wave.open(str(path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(samples.tobytes())
        data.append(
            dict(
                input=media(path).model_dump(),
                fold=i // 2,
                group_id=f"s{i // 2}",
                questions={
                    "pitch": dict(
                        type="choice",
                        instructions="Pitch?",
                        criteria={"high": None, "low": None},
                        label="high" if i % 2 else "low",
                    )
                },
            )
        )
    return data


def test_folded_cli_roundtrip(tmp_path, records, checkpoint, monkeypatch, capsys):
    source = tmp_path / "train.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    head = tmp_path / "head.safetensors"
    flags = ["--device", "cpu", "--model-path", str(checkpoint), "--offline"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mmev",
            "fit-audio",
            "--select-depth",
            "--train",
            str(source),
            "--output",
            str(head),
            *flags,
        ],
    )
    cli.main()
    trained = json.loads(capsys.readouterr().out)
    assert trained["examples"] == 4 and trained["folds"] == 2
    assert trained["selected"]["audio_layers"] == 1
    loaded = load_audio(head, model_path=checkpoint, device="cpu")
    assert trained["selected"] == loaded.info()
    assert len(loaded.encoder.tower.layers) == 1
    monkeypatch.setattr(
        sys,
        "argv",
        ["mmev", "classify-audio", str(tmp_path / "0.wav"), "--audio-head", str(head), *flags],
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result == loaded.classify(media(tmp_path / "0.wav")).model_dump()
    invalid = tmp_path / "wrong.safetensors"
    save_file(vars(loaded.head), str(invalid), metadata={**loaded._metadata(), "audio_layers": "0"})
    with pytest.raises(ValueError):
        load_audio(invalid, model_path=checkpoint, device="cpu")


def test_no_audio_overlap_or_mixed_questions(records, checkpoint):
    one = labeled(records[0])
    other = labeled(records[1])
    other.request.questions["pitch"].instructions = "Another question"
    for rows, message in [
        ([(1, one), (2, one)], "Duplicate"),
        ([(1, one), (2, other)], "same choice"),
        ([(True, one)], "fold name"),
        ([(1, one)], "two folds"),
    ]:
        with pytest.raises(ValueError, match=message):
            fit_audio(rows, model_path=checkpoint, device="cpu")


def test_group_leakage_rejected(tmp_path, records):
    records[-1]["group_id"] = records[0]["group_id"]
    source = tmp_path / "train.jsonl"
    source.write_text("\n".join(json.dumps(r) for r in records))
    with pytest.raises(ValueError, match="crosses folds"):
        list(folded_audio(source))


def test_depth_compares_held_out_predictions():
    # The first feature has no information and the second separates both folds.
    x = torch.tensor([[[0.0], [-1.0]], [[0.0], [1.0]], [[0.0], [-2.0]], [[0.0], [2.0]]])
    y = torch.tensor([0, 1, 0, 1])
    left = torch.tensor([True, True, False, False])
    scores, heads = _train_depths(x, y, [left, ~left], 2)
    assert scores == [2, 4]
    assert heads[1][0].weight.shape == (1, 2)
    with pytest.raises(ValueError, match="every class"):
        _train_depths(x, y, [y == 0, y == 1], 2)


@pytest.fixture
def transfer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import audio_transfer

    return audio_transfer


def test_audio_transfer_manifest_separation(transfer):
    wildlife = transfer.wildlife_test
    data = json.loads(wildlife.MANIFEST.read_text())
    wildlife._verify_split(data)
    assert len(set(transfer.spoken_test.DIGESTS)) == 200
    for key in ("original", "observation", "observer", "pcm"):
        first = data["test"]["Bird"][0]
        previous = first[key]
        first[key] = data["development"][0][key]
        with pytest.raises(ValueError, match="Repeated"):
            wildlife._verify_split(data)
        first[key] = previous


def test_paired_scores_resample_whole_groups(transfer):
    def trial(group, correct):
        t = [1.0, 0.0] if correct else [0.0, 1.0]
        return dict(
            group=group, target=t, selected=t, direct=[1.0, 0.0], balanced=t, three=t, full=t
        )

    rows = [trial(group, c) for group in (1, 2) for c in (True, False)]
    report = transfer.compare(rows, ["a", "b"])
    assert report["groups"] == 2
    assert report["selected_minus"]["direct"] == dict(fixed=2, broken=0, delta_ci95=[0.5, 0.5])
    assert report["methods"]["direct"]["accepted_errors"] == 2
    rows[0]["full"] = [-0.2, 1.2]
    with pytest.raises(ValueError, match="Invalid scores"):
        transfer.compare(rows, ["a", "b"])


def test_fixed_sound_classifier_roundtrip(tmp_path, records, monkeypatch):
    import mmev.audio_depth as depth
    from mmev.sound_models import signature

    class Frozen:
        kind = "audio"

        def __call__(self, waveform):
            return torch.tensor([abs(np.diff(waveform)).mean(), waveform.std()])

    Frozen.signature = signature("yamnet")
    plan = depth.fit_sound(Frozen(), [(r["fold"], labeled(r)) for r in records])
    path = tmp_path / "yamnet.safetensors"
    plan.selected.save(path)
    with pytest.raises(ValueError, match="CPU"):
        load_audio(path, device="cuda")
    monkeypatch.setattr(
        depth, "SoundEncoder", lambda name, **kw: Frozen() if name == "yamnet" else None
    )
    assert load_audio(path).info() == plan.selected.info()


def test_perch_windows():
    from mmev.sound_models import SoundEncoder, perch_input

    assert not perch_input(np.zeros(80000, np.float32)).any()
    x = np.sin(np.arange(200000, dtype=np.float32) * 0.12)
    y = perch_input(x[:4000])
    assert y.shape == (1, 160000)
    assert np.max(np.abs(y)) == pytest.approx(0.25)
    assert not y[0, 8000:].any()
    with pytest.raises(ValueError, match="five seconds"):
        perch_input(x)

    class Session:
        calls = 0

        def run(self, outputs, inputs):
            assert outputs == ["embedding"] and inputs["inputs"].shape == (1, 160000)
            self.calls += 1
            return [np.array([[self.calls]], dtype=np.float32)]

    encoder = SoundEncoder.__new__(SoundEncoder)
    encoder.name = "perch"
    encoder.session = Session()
    assert encoder(x).tolist() == [2.0]
    assert encoder.session.calls == 3


def test_confirmations_and_chart(transfer):
    import xml.etree.ElementTree as et
    from hashlib import sha256

    import audio_chart

    wildlife = transfer.wildlife_confirm
    raw = wildlife.MANIFEST.read_bytes()
    assert sha256(raw).hexdigest() == wildlife.SHA256
    manifest = json.loads(raw)
    wildlife._verify_split(manifest)
    manifest["Bird"][0]["observer"] = manifest["Insect"][0]["observer"]
    with pytest.raises(ValueError, match="observer"):
        wildlife._verify_split(manifest)
    speech = transfer.spoken_test
    assert not set(speech.SPEAKERS) & set(speech.CONFIRMATION_SPEAKERS)
    assert len(set(speech.DIGESTS + speech.CONFIRMATION_DIGESTS)) == 600
    root = audio_chart.ROOT
    report = json.loads((root / "report.json").read_text())
    rendered = audio_chart.render(report)
    assert rendered == (root / "accuracy.svg").read_text()
    et.fromstring(rendered)
    checks = json.loads((root / "replay.json").read_text())
    for task, model in [("wildlife", "perch"), ("digits", "selected")]:
        data = report["tasks"][task]
        counts = data["correct_by_layer"]
        assert data["selected"]["audio_layers"] == counts.index(max(counts)) + 1
        for split in ("test", "confirmation"):
            test = data[split]
            summary = checks[task][split]
            score = test["methods"][model]
            assert score["questions"] == summary["recordings"]
            assert score["correct"] == summary["correct"]
            for other, delta in test[model + "_minus"].items():
                baseline = test["methods"][other]
                assert baseline["questions"] == score["questions"]
                assert baseline["correct"] + delta["fixed"] - delta["broken"] == score["correct"]


def test_paired_window_results():
    root = Path(__file__).parents[1] / "results/audio-transfer"
    wildlife = json.loads((root / "report.json").read_text())["tasks"]["wildlife"]
    replay = json.loads((root / "windows.json").read_text())
    assert replay["head_sha256"] == wildlife["perch"]["model"]["head_sha256"]
    for split in ["test", "confirmation"]:
        panel = replay[split]
        ref = wildlife[split]["methods"]["perch"]
        first = panel["five_seconds"]
        extended = panel["up_to_thirty_seconds"]
        assert first["windows"] == first["recordings"] == extended["recordings"] == ref["questions"]
        for key in ["correct", "accepted_at_90", "accepted_errors"]:
            assert first[key] == ref[key]
        assert first["windows"] <= extended["windows"] <= 6 * first["windows"]
        assert extended["correct"] == first["correct"] + panel["fixed"] - panel["broken"]
        for label, count in ref["correct_by_class"].items():
            assert first[label] == count
        assert sum(extended[k] for k in ref["correct_by_class"]) == extended["correct"]


def test_packed_audio_exits(tmp_path, records, checkpoint, monkeypatch):
    from mmev import MMev
    from mmev.checkpoint import export_checkpoint
    from mmev.exits import AudioExit

    examples = [(r["fold"], labeled(r)) for r in records]
    fitted = fit_audio(examples, model_path=checkpoint, device="cpu").selected
    base = MMev(model_path=checkpoint, device="cpu")
    head = base.head
    head.exits.append(
        AudioExit(
            fitted.question,
            fitted.encoder.layers,
            **vars(fitted.head),
            temperature=fitted.temperature,
        )
    )
    out = tmp_path / "audio-packed"
    export_checkpoint(checkpoint, out, head, name="early", backbone="fixture", revision="v1")
    head.exits = torch.nn.ModuleList()
    engine = MMev.from_pretrained(out, device="cpu")
    assert engine.info()["audio_exits"][0]["depth"] == 1
    request = examples[0][1].request
    expected = fitted.predict(request).answers["pitch"]
    with monkeypatch.context() as mp:

        def reject(*args, **kwargs):
            pytest.fail("Unexpected language pass")

        mp.setattr(engine.backbone.language_model, "forward", reject)
        early = engine.predict(request).answers["pitch"]
        assert early.probabilities == pytest.approx(expected.probabilities, abs=1e-6)
        engine.balance_choices = True
        assert engine.predict(request).answers["pitch"].probabilities == early.probabilities
    engine.balance_choices = False
    changed = fitted.question.model_copy(update={"instructions": "Which pitch is absent?"})
    together = engine.decide(input=request.input, questions={"a": fitted.question, "b": changed})
    assert together.answers["a"] == early
    assert (
        together.answers["b"]
        == base.decide(input=request.input, questions={"a": fitted.question, "b": changed}).answers[
            "b"
        ]
    )
    for arg in ["text", [request.blocks[0], {"type": "text", "text": "high"}]]:
        assert engine.decide(input=arg, questions=request.questions) == base.decide(
            input=arg, questions=request.questions
        ).model_copy(update={"model": "mmev"})
