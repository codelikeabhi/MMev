import json
import math

import pytest

from mmev import MMev, mlx
from mmev.policy import PolicyCompiler
from mmev.routing import routing_context
from mmev.schema import Choice, DecisionRequest, Noul, Score

Q = Noul(instructions="Does it qualify?")
POLICY = "A parcel qualifies if its weight is at most 12."
RULE = "'Yes' if x0 <= 12 else 'No'"


def state(case):
    return {"policy": POLICY, "case": case}


def resolve(expression, case=None):
    return PolicyCompiler(lambda _: expression).resolve(
        state({"weight": 12} if case is None else case), Q
    )


@pytest.mark.parametrize(
    "expression",
    [
        "UNKNOWN",
        "yes",
        "('Yes' if x1 else 'No')",
        "'Yes' if x0 <= 11 else 'No'",
        "'Yes' if x0 else 'No'",
        "'Yes' if x0 > True else 'No'",
        "'Yes' if x0 == '12' else 'No'",
        "'Yes' if True else 'No'",
        "'Yes' if x0 > 12 else 'maybe'",
        "'Yes' if x0 > 12 else 'Yes'",
        "'Yes' if (x0 <= 12 or x1) else 'No'",
        "'Yes' if (x0 <= 12 or 12 == 12) else 'No'",
        "'Yes' if 12 in [x0] else 'No'",
        "'Yes' if (x0 ** 12) > 12 else 'No'",
        "'Yes' if x0 <= 12 else x0.__class__",
        "'Yes' if x0 <= 12 else ('No' if open('file') else 'Yes')",
        "'Yes' if x0 <= 12 else ('No' if x0[12] else 'Yes')",
        "'Yes' if x0 <= 12 else ('No' if x0 <= x9 else 'Yes')",
        "'Yes' if x0 <= 12 else ('No' if x0 > 12 else 12)",
        "'Yes' if " + "not " * 80 + "x0 <= 12 else 'No'",
        RULE + " " * 1024,
    ],
)
def test_invalid_translations_decline_including_unselected_branches(expression):
    assert resolve(expression) is None


@pytest.mark.parametrize(
    "case",
    [
        {},
        {"": 5},
        {"weight": 12.0},
        {"weight": 10**16},
        {"weight": [12]},
        {"weight": None},
        {"weight": "2025-02-29"},
        "The weight is 12. The weight is 17.",
        "A parcel of unknown weight",
        {f"w{i}": i for i in range(33)},
    ],
)
def test_bad_fields_decline(case):
    assert resolve(RULE, case) is None


def test_translations_reuse_schema_but_never_answers():
    prompts = []

    def translate(prompt):
        prompts.append(prompt)
        return RULE

    compiler = PolicyCompiler(translate)
    assert compiler.resolve(state({"weight": 12}), Q).key == "true"
    assert compiler.resolve(state({"weight": 999}), Q).key == "false"
    assert len(prompts) == 1
    assert "999" not in prompts[0]
    assert compiler.resolve(state("The weight is 7."), Q).key == "true"
    assert len(prompts) == 1
    assert compiler.resolve(state({"weight": "large"}), Q) is None
    compiler.resolve(state({"mass": 12}), Q)
    compiler.resolve(state({"weight": 12}), Noul(instructions="Is it light?"))
    compiler.resolve({**state({"weight": 12}), "policy": "Maximum 12."}, Q)
    compiler.resolve(state("Rush shipment. The weight is 10."), Q)
    assert len(prompts) == 6


def test_dates_boundaries_boolean_and_option_order():
    question = Choice(instructions="Route it.", criteria={"slow": None, "fast": None})
    compiler = PolicyCompiler(lambda _: "'fast' if x0 and 0 <= x1 - x2 <= 2 else 'slow'")
    sample = {
        "policy": "Fast for active periods of 0 through 2 days.",
        "case": {"start": "February 28, 2024", "end": "2024-03-01", "active": True},
    }
    assert compiler.resolve(sample, question).key == "fast"
    sample["case"]["end"] = "2024-02-27"
    assert compiler.resolve(sample, question).key == "slow"
    sample["case"]["active"] = False
    sample["case"]["end"] = "2024-02-29"
    assert compiler.resolve(sample, question).key == "slow"


def test_named_score_levels_and_prose_dates():
    q = Score(instructions="Rate delay.", criteria=["early", "on time", "late"])
    expr = "'early' if x0 < x1 else ('late' if x0 > x1 else 'on time')"
    c = PolicyCompiler(lambda _: expr)
    s = {
        "policy": "Compare arrival with the deadline.",
        "case": "The deadline is May 5, 2025. The arrival was on 2025-05-05.",
    }
    assert c.resolve(s, q).key == "1"
    assert c.resolve(s, q.model_copy(update={"criteria": ["late", "late"]})) is None
    s["case"] = "The deadline is May 5, 2025. The arrival was on 2025-05-06."
    assert c.resolve(s, q).key == "2"


def test_nested_logic_with_text_and_flags():
    expr = "'Yes' if ((x1 == x2) if not x0 else (x1 != x2)) else 'No'"
    assert resolve(expr, {"flag": True, "left": "a", "right": "b"}).key == "true"
    assert resolve(expr, {"flag": False, "left": "a", "right": "b"}).key == "false"
    assert resolve("'Yes' if (-x0 + x1) <= 12 else 'No'", {"a": 5, "b": 17}).key == "true"


def test_declines_malformed_json_and_unrepresented_inputs():
    c = PolicyCompiler(lambda _: pytest.fail("unexpected translation"))
    for parts in [
        [],
        ["hello"],
        ["{bad}"],
        ['{"policy":"x","case":{"a":1,"a":2}}'],
        [json.dumps({**state({"w": 5}), "other": True})],
        [json.dumps(state({"w": 5})), "more"],
    ]:
        assert c.score(parts, Q, 0.9) is None


def test_opt_in_and_fallback_match_served_probabilities(monkeypatch):
    base = MMev.from_scorer("test", lambda _, q: {"false": 0, "true": 2})
    c = PolicyCompiler(lambda _: RULE)
    monkeypatch.setattr(mlx, "qwen_components", lambda *a, **kw: (base, c))
    assert mlx.qwen_text() is base
    model = mlx.qwen_text(calendar=True, policy_confidence=0.9, temperature=2)
    request = DecisionRequest(state=state({"weight": 14}), questions={"test": Q})
    assert model.predict(request).answers["test"].noul == pytest.approx(0.1)
    ordinary = DecisionRequest(input="plain text", questions={"test": Q})
    assert model.predict(ordinary).answers["test"].noul == pytest.approx(1 / (1 + math.exp(-1)))
    assert c.translate.cache_info().misses == 1
    with pytest.raises(ValueError):
        mlx.qwen_text(policy_confidence=1.0)
    with pytest.raises(ValueError):
        mlx.qwen_text(temperature=float("nan"))


def test_routing_context_keeps_options_and_handles_no_tools():
    tool = {
        "name": "lookup",
        "parameters": {"required": ["city"], "properties": {"units": {"default": "metric"}}},
    }
    text = routing_context([json.dumps(tool)], "weather?")
    assert text == routing_context([tool], "weather?")
    assert 'Required arguments: ["city"]' in text
    assert "metric" in text and text.endswith("weather?")
    assert "No tools" in routing_context("none", "request")
    assert "free-form" in routing_context(["free-form"], "request")
    with pytest.raises(ValueError):
        routing_context("bad", "request")
