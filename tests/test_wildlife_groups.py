import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from mmev import SoundEncoder, load_audio
from mmev.schema import Choice
from mmev.sound_models import group_features, label_groups
from mmev.specialist import Ridge, Specialist

GROUPS = {"B": [5, 2, 3, 7], "A": [0, 1, 4]}


def test_relative_scores_ignore_offsets_and_other_labels():
    groups = label_groups(GROUPS)
    assert list(groups) == ["A", "B"]
    indices = [np.array(g) for g in groups.values()]
    scores = np.arange(14795, dtype=np.float32)
    expected = [-1.5, -4.5, -5.5, 1.5, -0.5, -2.5]
    assert group_features(scores, indices).tolist() == expected
    assert group_features(scores + 100, indices).tolist() == expected
    scores[0] = np.nan
    with pytest.raises(ValueError):
        group_features(scores, indices)


@pytest.mark.parametrize(
    "group", [[0, 1], [1, 1, 2], [0, 1, 3], [0, 1, 14795], [-1, 0, 1], [True, 0, 1]]
)
def test_group_indices_must_be_disjoint_and_in_range(group):
    with pytest.raises(ValueError):
        label_groups({**GROUPS, "A": group})


def test_grouped_head_carries_its_own_mapping(tmp_path, monkeypatch):
    import mmev.sound_models as sound

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, names, feed):
            assert names == ["label"] and feed["inputs"].shape == (1, 160000)
            return [np.arange(14795, dtype=np.float32)[None, :]]

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(SessionOptions=SimpleNamespace, InferenceSession=Session),
    )
    monkeypatch.setitem(
        sound.MODELS, "perch", ("repo", "rev", "fake", hashlib.sha256(b"").hexdigest())
    )
    (tmp_path / "fake").touch()
    enc = SoundEncoder("perch", model_path=tmp_path, groups=GROUPS)
    question = Choice(instructions="Group?", criteria={"A": None, "B": None})
    weights = Ridge(torch.zeros(6), torch.ones(6), torch.eye(6, 2))
    model = Specialist(enc, question, weights, 1.0)
    file = tmp_path / "head.safetensors"
    model.save(file)
    loaded = load_audio(file, model_path=tmp_path)
    assert loaded.info() == model.info()
    assert loaded.encoder(np.zeros(90000, dtype=np.float32)).tolist() == [
        -1.5,
        -4.5,
        -5.5,
        1.5,
        -0.5,
        -2.5,
    ]
    assert sound.signature("perch") != loaded.revision
    metadata = model._metadata()
    metadata["perch_groups"] = json.dumps({"B": [2, 3, 5], "A": [0, 1, 4]})
    save_file(vars(weights), str(file), metadata=metadata)
    with pytest.raises(ValueError, match="signature"):
        load_audio(file, model_path=tmp_path)


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import wildlife_groups

    return wildlife_groups


def test_holdout_is_disjoint(study):
    panel = study.wildlife_holdout
    manifest = panel._locked(panel)
    panel._verify_split(manifest)
    prior = panel._locked(panel.wildlife_confirm)
    for key in ("observer", "observation", "sound", "original", "pcm"):
        edited = {
            **manifest,
            "Bird": [{**manifest["Bird"][0], key: prior["Bird"][0][key]}, *manifest["Bird"][1:]],
        }
        with pytest.raises(ValueError, match="Repeated"):
            panel._verify_split(edited)


def test_paired_summary_and_review(study):
    predictions = {k: np.eye(3)[[0, 2, 1]] for k in study.METHODS}
    predictions["grouped222"] = [[0.8, 0.1, 0.1], [0, 1, 0], [0, 0, 1]]
    result = study.summarize(predictions, list(study.CLASSES))
    score = result["methods"]["grouped222"]
    assert score["correct"] == 3
    assert score["accepted_at_90"] == 2
    assert score["accepted_errors"] == 0
    assert result["methods"]["embedding222"]["accepted_errors"] == 2
    assert result["grouped222_minus"]["embedding222"]["fixed"] == 2
    assert result["grouped222_minus"]["embedding222"]["broken"] == 0
    predictions["embedding222"] = predictions["embedding222"][:-1]
    with pytest.raises(ValueError, match="Incomplete"):
        study.summarize(predictions, list(study.CLASSES))
