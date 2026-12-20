import numpy as np
import pytest

from mmev import Choice, DecisionRequest, Noul, Score
from mmev.model import answer
from mmev.review import alternatives, branches, review, scores
from mmev.schema import Result

CHOICE = Choice(instructions="Which color?", criteria={"B": "blue", "A": "red"})


def test_views_preserve_order_and_binary_direction():
    qs = branches(CHOICE)
    assert qs[1].criteria == ["red", "blue"]
    assert qs[2].criteria == ["blue", "red"]
    answers = [
        answer(q, p)
        for q, p in zip(
            qs, [[0.2, 0.8], [0.2, 0.8], [0.8, 0.2], [0.9, 0.1], [0.05, 0.95]], strict=True
        )
    ]
    z = scores(qs, answers)
    np.testing.assert_allclose(z[:3], np.log([[0.2, 0.8]] * 3))
    np.testing.assert_allclose(z[-1], np.log([1 / 9, 19]))
    assert alternatives(
        Noul(
            instructions="Valid?",
            criteria={"true_description": "Pass", "false_description": "Fail"},
        )
    ) == ["No. Fail", "Yes. Pass"]
    assert alternatives(Choice(instructions="Pick", criteria={"go_now": None, "stop": "Halt"})) == [
        "go now",
        "stop. Halt",
    ]


def test_packed_review_isolation_and_usage(model, assert_answers_close):
    questions = {
        "0": CHOICE,
        "1": Noul(instructions="Is it red?"),
        "n": Score(instructions="Rate it", criteria=["poor", "fair", "excellent"]),
    }
    request = DecisionRequest(input="a blue sample", questions=questions)
    direct = model.predict(request)
    packed = review(request, model.predict)
    assert packed.usage.total_tokens > direct.usage.total_tokens
    assert packed.answers["n"].legend == direct.answers["n"].legend
    assert packed.answers.keys() == questions.keys()
    for key, q in questions.items():
        solo = review(DecisionRequest(input=request.input, questions={"x": q}), model.predict)
        assert_answers_close(packed.answers[key], solo.answers["x"], atol=5e-4)


def test_extra_views_keep_user_distribution_and_valid_inputs():
    q = CHOICE.model_copy(update=dict(instructions="x" * 4096))
    assert branches(q) == [q]
    request = DecisionRequest(input="context", questions={"ask": q})
    direct = Result(usage=None, answers={"0": answer(q, [0.0, 1.0])})
    assert review(request, lambda _: direct).answers["ask"] == direct.answers["0"]
    with pytest.raises(ValueError, match="temperature"):
        review(request, lambda _: direct, temperature=0)


def test_review_split_large_request_and_calibration():
    calls = []

    def predict(req):
        calls.append(len(req.questions))
        return Result(
            usage=None, answers={k: answer(q, [0.1, 0.9]) for k, q in req.questions.items()}
        )

    req = DecisionRequest(input="example", questions={str(i): CHOICE for i in range(14)})
    a = review(req, predict)
    assert max(calls) <= 64 and sum(calls) == 70
    b = review(req, predict, temperature=3.5)
    assert a.answers["0"].choice == b.answers["0"].choice == "B"
    assert a.answers["0"].confidence > b.answers["0"].confidence
    mixed = DecisionRequest(
        input={"type": "image", "mime_type": "image/png", "data": "AA=="}, questions=req.questions
    )
    with pytest.raises(ValueError, match="text input"):
        review(mixed, predict)


def test_confidence_scaling_preserves_winners_and_usage(model):
    from mmev.review import calibrate_text

    req = DecisionRequest(
        input="example",
        questions={
            "a": CHOICE,
            "b": Noul(instructions="true?"),
            "c": Score(instructions="Rate it", criteria=["low", "high"]),
        },
    )
    result = model.predict(req)
    for k, q in req.questions.items():
        result.answers[k] = answer(q, [0.2, 0.8])
    updated = calibrate_text(req, result, temperature=3.5)
    assert updated.usage == result.usage
    assert updated.answers["a"].choice == "B"
    assert result.answers["a"].confidence == 0.8
    assert 0.5 < updated.answers["c"].score < 0.8
    for a in updated.answers.values():
        assert 0.5 < a.confidence < 0.8
    for invalid in (float("nan"), float("inf"), 0, -1):
        with pytest.raises(ValueError, match="Invalid temperature"):
            calibrate_text(req, result, temperature=invalid)
    modified = req.model_copy(update={"questions": {"a": CHOICE}})
    with pytest.raises(ValueError, match="one answer"):
        calibrate_text(modified, result, temperature=1)


def test_review_budget_compares_actual_packed_token_counts(model):
    from mmev.review import plan

    short = DecisionRequest(input="red", questions={"q": CHOICE})
    window = model.backbone.config.text_config.sliding_window
    direct, cost = plan(short, model.processor, window)
    assert direct == cost == model.predict(short).usage.total_input_tokens
    long = DecisionRequest(input="red " * 360, questions={"q": CHOICE})
    direct, cost = plan(long, model.processor, window)
    assert direct < cost <= 2 * direct
    assert cost == review(long, model.predict).usage.total_input_tokens
    with pytest.raises(ValueError, match="one text question"):
        plan(
            long.model_copy(update=dict(questions={"q": CHOICE, "other": CHOICE})),
            model.processor,
            window,
        )


def test_budgeted_review_keeps_short_questions_direct(model):
    from mmev.review import budgeted_review, calibrate_text

    req = DecisionRequest(input="red", questions={"q": CHOICE})
    expected = calibrate_text(req, model.predict(req), temperature=3.5)
    assert budgeted_review(model, req, temperature=3.5) == expected
    req = DecisionRequest(input="red " * 360, questions={"q": CHOICE})
    assert budgeted_review(model, req, temperature=3.5) == review(
        req, model.predict, temperature=3.5
    )
