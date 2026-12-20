"""Exercise the fitted layer without downloading model or dataset weights."""

import json
import shutil

import numpy as np
import pytest
import torch

from benchmarks.flagship import Panel, fit_weight, load_panels
from mmev import MMev
from mmev.checkpoint import export_checkpoint
from mmev.schema import DecisionRequest
from mmev.support import Support


def test_support_isolated_by_question_and_similarity():
    gate = Support(
        torch.ones(2), torch.tensor([[1.0, 0.0]]), torch.tensor([[0.25, 0.75]]), torch.tensor([2])
    )
    values = gate(
        torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]), torch.tensor([2, 2, 0, -2])
    )
    assert values.flatten().tolist() == [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="Invalid support"):
        Support(gate.scale, gate.centers, torch.ones(1, 2), gate.codes)
    with pytest.raises(ValueError, match="Not enough"):
        Support.fit(torch.ones(4, 3), ["a"] * 4, torch.tensor([2] * 4))


def test_split_guard_checks_file_reuse(tmp_path):
    folder = tmp_path / "fold"
    folder.mkdir()
    for i, split in enumerate(["train", "test"]):
        record = dict(
            source="files", split=split, group=str(i), request=str(i), inputs=["common", str(i)]
        )
        np.savez(folder / f"{i}.npz", record=json.dumps(record), features=np.zeros((1, 4)))
    with pytest.raises(ValueError, match="crosses splits"):
        load_panels(tmp_path, ["fold"])


def test_optimizer_and_packed_scoring_agree(checkpoint, tmp_path):
    # Match the production Gemma logit cap without changing the shared tiny fixture.
    checkpoint = shutil.copytree(checkpoint, tmp_path / "backbone")
    config = checkpoint / "config.json"
    values = json.loads(config.read_text(encoding="utf-8"))
    values["text_config"]["final_logit_softcapping"] = 30.0
    config.write_text(json.dumps(values), encoding="utf-8")
    engine = MMev(model_path=checkpoint, device="cpu")
    head = engine.head
    generator = torch.Generator().manual_seed(71)
    examples = []
    questions = {
        "verify": {"type": "noul", "instructions": "Approved?"},
        "route": {
            "type": "choice",
            "instructions": "Next?",
            "criteria": {"a": None, "b": None, "c": None},
        },
        "rating": {"type": "score", "instructions": "Rate it", "criteria": ["low", "high"]},
    }
    specs = DecisionRequest(input="receipt", questions=questions).questions
    for i in range(32):
        x = torch.randn(3, head.weight.shape[1], generator=generator)
        labels = torch.eye(2)[i % 2].tolist()
        record = dict(
            source="demo",
            group=str(i),
            types=["text", "document"],
            questions=questions,
            targets=dict(verify=labels, route=torch.eye(3)[i % 3].tolist(), rating=labels),
        )
        examples.append((record, x.numpy()))
    panel = Panel(examples)
    weight = fit_weight(panel, head.original, 0.1)
    assert not torch.equal(weight, head.original)
    assert torch.nn.functional.cross_entropy(
        panel.logits(weight), panel.y
    ) < torch.nn.functional.cross_entropy(panel.logits(head.original), panel.y)
    with torch.no_grad():
        head.weight.copy_(weight)
    head.support = Support.fit(panel.x, panel.groups, panel.codes)
    directory = tmp_path / "trained"
    export_checkpoint(
        checkpoint, directory, head, name="candidate", backbone="fixture", revision="v1"
    )
    other = MMev.from_pretrained(directory, device="cpu").head
    assert other.softcap == 30
    actual = other(panel.x, list(specs.values()) * 32)
    expected = panel.logits(weight, head.original, head.support)
    torch.testing.assert_close(actual, expected)
    for i, q in enumerate(specs.values()):
        alone = other(panel.x[i : i + 1], [q])
        torch.testing.assert_close(alone[0], actual[i, : alone.shape[1]])
    assert torch.equal(other.original, head.original)
