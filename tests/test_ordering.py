import pytest

from mmev import Choice, DecisionRequest, MMev, Noul, Score
from mmev.model import answer
from mmev.ordering import average, balance, rotations
from mmev.packing import PackedLimitError
from mmev.schema import Result, TokenCount, Usage

CHOICE = Choice(instructions="Choose", criteria={"z": "zebra", "a": "apple", "x": "xylophone"})


def test_key_alignment_and_position_bias():
    views = list(rotations(CHOICE))
    assert [list(q.criteria) for q in views] == [list("axz"), list("xza"), list("zax")]
    assert all(v.criteria == CHOICE.criteria for v in views)
    biased = average(CHOICE, [answer(v, [1.0, 0.0, 0.0]) for v in views])
    assert list(biased.probabilities.values()) == pytest.approx([1 / 3] * 3)
    assert biased.choice == "a"
    stable = average(CHOICE, [answer(v, [float(k == "z") for k in v.criteria]) for v in views])
    assert stable.choice == "z" and stable.confidence == 1


def test_single_packed_pass_and_mixed_questions(checkpoint, assert_answers_close):
    m = MMev(model_path=checkpoint, device="cpu", balance_choices=True)
    assert m.info()["balance_choices"]
    calls = []
    hook = m.backbone.register_forward_hook(lambda *args: calls.append(1))
    questions = {
        "choice": CHOICE,
        "x": Noul(instructions="red?"),
        "score": Score(instructions="How good?", criteria=["bad", "good"]),
    }
    result = m.decide(input="red", questions=questions)
    hook.remove()
    assert calls == [1]
    m.balance_choices = False
    base = m.decide(input="red", questions=questions)
    for k in ("x", "score"):
        assert_answers_close(result.answers[k], base.answers[k], atol=5e-4)
    assert result.usage.total_tokens > base.usage.total_tokens
    # Calling decide again would canonicalize each view back to sorted keys.
    single = DecisionRequest(input="red", questions={"a": CHOICE})
    ordered = list(rotations(CHOICE))
    independent = [
        m.predict(single.model_copy(update={"questions": {"a": q}})).answers["a"] for q in ordered
    ]
    assert [list(a.probabilities) for a in independent] == [list("axz"), list("xza"), list("zax")]
    assert result.answers["choice"].probabilities == pytest.approx(
        average(CHOICE, independent).probabilities,
        abs=5e-4,
    )


def test_expansion_splits_and_counts_repeated_inputs():
    calls = []

    def predict(request):
        n = len(request.questions)
        assert n <= 64
        if n > 20:
            raise PackedLimitError("context")
        calls.append(n)
        return Result(
            answers={k: answer(q, [1.0, 0.0, 0.0]) for k, q in request.questions.items()},
            usage=Usage(
                total_tokens=n + 4,
                total_input_tokens=n + 4,
                input_tokens_by_modality=[TokenCount(modality="text", tokens=n + 4)],
            ),
        )

    request = DecisionRequest(input="red", questions={str(i): CHOICE for i in range(30)})
    result = balance(request, predict)
    assert list(result.answers) == list(request.questions)
    assert result.usage.total_tokens == 90 + 4 * len(calls)
    assert sum(calls) == 90
    assert all(a.choice == "a" for a in result.answers.values())


@pytest.mark.parametrize("kind", [ValueError, PackedLimitError])
def test_does_not_hide_backend_errors(kind):
    def bad(request):
        raise kind("failed")

    with pytest.raises(kind, match="failed"):
        balance(DecisionRequest(input="red", questions={"q": CHOICE}), bad)
