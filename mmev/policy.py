"""Opt-in, model-translated policies. Interpret a small expression grammar, never Python code."""

import ast
import json
import math
import operator
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from .packing import options
from .schema import Choice, Noul, Score

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
DATES = re.compile(
    r"\b(?:(\d{4})-(\d{2})-(\d{2})|(" + "|".join(MONTHS) + r") (\d{1,2}), (\d{4}))\b", re.I
)


def parse_day(match):
    year, month, day, name, d, y = match.groups()
    if name:
        return date(int(y), MONTHS.index(name.title()) + 1, int(d))
    return date(int(year), int(month), int(day))


def calendar_fact(text):
    """Only add a difference for two explicit, unambiguous calendar dates."""
    dates = []
    for m in DATES.finditer(text):
        if len(dates) == 2:
            return ""
        try:
            when = parse_day(m)
        except ValueError:
            return ""
        dates.append((m[0], when))
    if len(dates) != 2:
        return ""
    (a, first), (b, second) = dates
    n = (second - first).days
    if not n:
        return f"{a} and {b} are the same calendar date."
    unit = "day" if abs(n) == 1 else "days"
    return f"{b} is {abs(n)} calendar {unit} {'after' if n > 0 else 'before'} {a}."


_RELATIONS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}
_INSTRUCTIONS = """Translate the policy into ONE Python conditional expression. Return only the expression. Do not use functions or attributes. Never invent data. Return UNKNOWN if the fields cannot answer the question.
Each result must be a quoted option name. Compute the full logical condition first, then select the option. Use parentheses, comparisons, and, or, not, +, - and if/else. Use day-number subtraction for elapsed days. Use all required conditions and ignore irrelevant fields. For "if A use B, otherwise use C" write (B if A else C), including both branches.

Example: To qualify, weight x0 must be below 90 and license x1 must be valid.
'qualified' if (x0 < 90 and x1) else 'unqualified'
Example: If premium x0 is true, require rating x1 above 3, otherwise require rating x1 above 5.
'pass' if ((x1 > 3) if x0 else (x1 > 5)) else 'fail'
"""


@dataclass(frozen=True)
class PolicyDecision:
    key: str
    expression: str
    fields: tuple[str, ...]


def _extract(case):
    """Read simple field assertions and dated events. Keep other sentences as context."""
    if isinstance(case, dict):
        return case, ""
    if not isinstance(case, str) or len(case) > 8000:
        raise ValueError
    fields = {}
    extra = []
    for sentence in re.split(r"\.\s+", case.strip().removesuffix(".")):
        day = DATES.search(sentence)
        match = re.fullmatch(r"(?:The )?(.+?) is \$?(-?\d+|[A-Za-z]+)( years old)?", sentence)
        if day and day.end() == len(sentence):
            key = sentence[: day.start()].strip()
            value = parse_day(day)
        elif match:
            key, raw, unit = match.groups()
            key += unit or ""
            value = (
                int(raw) if raw.lstrip("-").isdigit() else {"yes": True, "no": False}.get(raw, raw)
            )
        else:
            extra.append(sentence)
            continue
        if key in fields:
            raise ValueError
        fields[key] = value
    return fields, ". ".join(extra)


def _schema(case):
    fields, rest = _extract(case)
    if not 1 <= len(fields) <= 32 or not all(isinstance(k, str) for k in fields):
        raise ValueError
    names = []
    values = {}
    for i, name in enumerate(sorted(fields)):
        if not name.strip() or len(name) > 200 or not name.isprintable():
            raise ValueError
        value = fields[name]
        if isinstance(value, str) and (match := DATES.fullmatch(value)):
            value = parse_day(match)
        if isinstance(value, date):
            kind = "date as day number"
            value = value.toordinal()
        elif type(value) is int and abs(value) < 10**15:
            kind = "integer"
        elif type(value) is bool:
            kind = "boolean"
        elif isinstance(value, str) and 0 < len(value) <= 256:
            kind = "string"
        else:
            raise ValueError
        names.append(f"{name} ({kind})")
        values[f"x{i}"] = value
    return tuple(names), values, rest


def _expression(text):
    if not isinstance(text, str) or len(text) > 1024 or not text.isascii():
        raise ValueError
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (RecursionError, SyntaxError) as e:
        raise ValueError from e
    if not isinstance(tree, ast.IfExp) or sum(1 for _ in ast.walk(tree)) > 128:
        raise ValueError
    return tree


def _compute(node, values):
    """All branches are visited, even the branch that won't win on this case."""
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    if isinstance(node, ast.Constant) and (
        (type(node.value) is int and abs(node.value) < 10**15) or type(node.value) in (bool, str)
    ):
        return node.value
    if isinstance(node, ast.IfExp):
        test = _compute(node.test, values)
        yes, no = _compute(node.body, values), _compute(node.orelse, values)
        if type(test) is bool and type(yes) is type(no):
            return yes if test else no
    if isinstance(node, ast.UnaryOp):
        x = _compute(node.operand, values)
        if type(x) is bool and isinstance(node.op, ast.Not):
            return not x
        if type(x) is int and isinstance(node.op, ast.USub):
            return -x
    if isinstance(node, ast.BinOp):
        a, b = _compute(node.left, values), _compute(node.right, values)
        if type(a) is type(b) is int:
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
    if isinstance(node, ast.BoolOp):
        args = [_compute(x, values) for x in node.values]
        if all(type(x) is bool for x in args):
            return all(args) if isinstance(node.op, ast.And) else any(args)
    if isinstance(node, ast.Compare):
        a = _compute(node.left, values)
        passed = True
        for op, right in zip(node.ops, node.comparators, strict=True):
            b = _compute(right, values)
            fn = _RELATIONS.get(type(op))
            if (
                not fn
                or type(a) is not type(b)
                or (type(a) is not int and not isinstance(op, (ast.Eq, ast.NotEq)))
            ):
                raise ValueError
            passed &= fn(a, b)
            a = b
        return passed
    raise ValueError


def _outcomes(node):
    if isinstance(node, ast.IfExp):
        if not any(isinstance(v, ast.Name) for v in ast.walk(node.test)):
            raise ValueError
        return _outcomes(node.body) | _outcomes(node.orelse)
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ValueError
    return {node.value}


def _grounded(tree, rule):
    """Reject comparisons with no variable or integer constants absent from the rule."""
    numbers = set(re.findall(r"\b\d+\b", rule))
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and not any(
            isinstance(child, ast.Name) for child in ast.walk(node)
        ):
            return False
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and str(node.value) not in numbers
        ):
            return False
    return True


def _choices(q):
    if isinstance(q, Choice):
        return list(q.criteria), q.criteria
    if isinstance(q, Score):
        return list(q.criteria), {}
    if isinstance(q, Noul):
        return ["No", "Yes"], (
            {"No": q.criteria.false_description, "Yes": q.criteria.true_description}
            if q.criteria
            else {}
        )
    raise ValueError


def policy_probabilities(keys, winner, confidence):
    """Allocate the remaining probability uniformly across the other options."""
    if winner not in keys or not 1 / len(keys) < confidence < 1:
        raise ValueError("Expected a valid option and confidence above chance and below 1")
    return [confidence if key == winner else (1 - confidence) / (len(keys) - 1) for key in keys]


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return obj


class PolicyCompiler:
    """Cache translations by policy, field schema, context and question. Never cache decisions."""

    def __init__(self, translate, *, cache_size=128):
        self.translate = lru_cache(maxsize=cache_size)(translate)

    def resolve(self, state, question):
        if not isinstance(state, dict) or set(state) != {"policy", "case"}:
            return None
        policy = state["policy"]
        if not isinstance(policy, str) or not policy.strip() or len(policy) > 4096:
            return None
        try:
            names, values, rest = _schema(state["case"])
            labels, descriptions = _choices(question)
            if len(set(labels)) != len(labels):
                return None
            prompt = "\n".join(
                [
                    _INSTRUCTIONS,
                    "Policy: " + policy,
                    "Fields:",
                    *(f"x{i}: {name}" for i, name in enumerate(names)),
                    *(["Other context: " + rest] if rest else []),
                    "Question: " + question.instructions,
                    "Options:",
                    *(
                        repr(k) + (" = " + descriptions[k] if descriptions.get(k) else "")
                        for k in labels
                    ),
                    "Expression:",
                ]
            )
            expression = self.translate(prompt)
            tree = _expression(expression)
            if _outcomes(tree) != set(labels) or not _grounded(
                tree, policy + "\n" + question.instructions
            ):
                return None
            result = _compute(tree, values)
            key = options(question)[labels.index(result)]
            return PolicyDecision(key, expression, names)
        except ValueError:
            return None

    def resolve_parts(self, parts, question):
        if (
            len(parts) != 1
            or not isinstance(parts[0], str)
            or not parts[0].lstrip().startswith("{")
        ):
            return None
        try:
            state = json.loads(parts[0], object_pairs_hook=_unique)
        except (ValueError, RecursionError):
            return None
        return self.resolve(state, question)

    def score(self, parts, question, confidence):
        decision = self.resolve_parts(parts, question)
        if decision is None:
            return None
        keys = options(question)
        probs = policy_probabilities(keys, decision.key, confidence)
        return dict(zip(keys, map(math.log, probs), strict=True))
