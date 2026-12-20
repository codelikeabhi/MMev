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


def test_v2_mask_and_vocabulary_roundtrip(checkpoint, tmp_path):
    from mmev.checkpoint import PackedCheckpoint
    from mmev.training import fit

    engine = MMev(model_path=checkpoint, device="cpu")
    head = engine.head
    request = DecisionRequest(
        input="text",
        questions={
            "color": dict(
                type="choice", instructions="Color?", criteria={"red": None, "blue": None}
            ),
            "other": dict(
                type="choice", instructions="Other?", criteria={"low": None, "high": None}
            ),
        },
    )
    width = head.weight.shape[1]
    x = torch.ones((2, width))
    specs = list(request.questions.values())
    t = Support.modality(["text"])
    assert Support.modality(["text", "text"]) == t
    assert Support.modality(["document", "text"]) != t
    code = Support.schema(t, "choice", specs[0].criteria)
    assert code != Support.schema(t, "choice", list(reversed(specs[0].criteria)))
    base = head(x, specs)
    head.support = Support(
        torch.ones(width),
        torch.nn.functional.normalize(x[:1]),
        torch.tensor([[0.1, 0.7]]),
        torch.tensor([code]),
    )
    head.active = torch.zeros(32, dtype=torch.bool)
    head.active[t] = True
    with torch.no_grad():
        head.weight[2, 0] += 1
    path = tmp_path / "new"
    export_checkpoint(checkpoint, path, head, name="candidate", backbone="fixture", revision="rev")
    assert PackedCheckpoint.read(path).format == "mmev-packed-v2"
    model = MMev.from_pretrained(path, device="cpu")
    altered = model.head(x, specs, modalities=t)
    assert not torch.equal(altered[0], base[0])
    torch.testing.assert_close(altered[1], base[1])
    torch.testing.assert_close(
        model.head(x, specs, modalities=Support.modality(["document"])), base
    )
    with pytest.raises(ValueError, match="requires the request modalities"):
        model.head(x, specs)
    with pytest.raises(ValueError, match="shared layer"):
        fit(model, None, [], tmp_path / "untrained")


def test_grouped_audit_rejects_misaligned_probabilities():
    from benchmarks.flagship import compare_predictions

    r = dict(
        source="audit",
        group="one",
        types=["image"],
        questions={"q": dict(type="noul")},
        targets={"q": [1.0, 0.0]},
    )
    panel = Panel([(r, np.ones((1, 2)))])
    a = np.array([[0.0, 1.0]])
    b = a[:, ::-1]
    stats = compare_predictions(panel, a, b, subsets={"primary": ["audit"]})
    assert stats["primary"]["accuracy_change_95"] == [1.0, 1.0]
    for bad in (np.ones((1, 3)), a * 2, a * np.nan):
        with pytest.raises(ValueError, match="Invalid probabilities"):
            compare_predictions(panel, a, bad, subsets={})


def test_saved_replay_validates_schema_identity_and_probabilities(model, tmp_path):
    from benchmarks.flagship_data import Item
    from benchmarks.flagship_replay import save_reference, verify
    from mmev.evaluation import distributions, labeled

    def item(order):
        q = dict(type="noul", instructions="Good?", label=True)
        return Item(
            "audit", "text", "demo", labeled(dict(input="good", questions=dict.fromkeys(order, q)))
        )

    sample = item("ab")
    result = model.predict(sample.example.request)
    expected = np.array([p for _, p, _ in distributions(sample.example, result)])
    source = tmp_path / "private.npz"
    save_reference(source, [sample], expected, model.info())
    with pytest.raises(FileExistsError):
        save_reference(source, [sample], expected, model.info())
    assert verify(source, model, [sample])["changed_top_choices"] == 0
    with pytest.raises(ValueError, match="question order"):
        verify(source, model, [item("ba")])
    with pytest.raises(ValueError, match="Incomplete"):
        verify(source, model, [])
    wrong = tmp_path / "wrong.npz"
    save_reference(wrong, [sample], expected, {**model.info(), "revision": "other"})
    with pytest.raises(ValueError, match="exact checkpoint"):
        verify(wrong, model, [sample])
    bad = tmp_path / "non-finite.npz"
    save_reference(bad, [sample], np.full_like(expected, np.nan), model.info())
    with pytest.raises(ValueError, match="Invalid reference"):
        verify(bad, model, [sample])


def test_published_flagship_counts_and_chart():
    from pathlib import Path

    from benchmarks.flagship_chart import figure

    folder = Path(__file__).resolve().parents[1] / "results/flagship-v2"
    stats = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    assert figure(stats) == (folder / "accuracy.svg").read_text(encoding="utf-8")
    for name in ("original_vs_v2", "v1_vs_v2"):
        result = stats[name]
        sources = result["sources"]
        for method in ("baseline", "fitted"):
            assert sum(row[method]["questions"] for row in sources.values()) == stats["questions"]
            for metric in ("correct", "questions"):
                selected = sum(
                    row[method][metric]
                    for key, row in sources.items()
                    if key != "mixed-receipts" and not key.startswith("pdf-")
                )
                assert result["primary"][method][metric] == selected
        for pair in sources.values():
            assert (
                pair["fitted"]["correct"] - pair["baseline"]["correct"]
                == pair["fixed"] - pair["regressed"]
            )
    assert stats["original_vs_v2"]["primary"]["fitted"] == stats["v1_vs_v2"]["primary"]["fitted"]
