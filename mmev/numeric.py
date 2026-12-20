"""Conservative percentage comparisons on native PDF text.

Only an explicit, quoted field and threshold can trigger this rule. The values
come from PDFium's text layer, which may differ from visible page content.
No OCR, synonym matching, implicit fraction conversion, or missing-value guess.
"""

import operator
import re
from dataclasses import dataclass
from decimal import Decimal

from .media import decode
from .schema import DecisionRequest, Noul

_OPERATORS = {
    ">=": operator.ge,
    ">": operator.gt,
    "<=": operator.le,
    "<": operator.lt,
    "==": operator.eq,
}
_ALIASES = {
    "at least": ">=",
    "greater than or equal to": ">=",
    "≥": ">=",
    "at most": "<=",
    "less than or equal to": "<=",
    "≤": "<=",
    "above": ">",
    "more than": ">",
    "greater than": ">",
    "below": "<",
    "less than": "<",
    "under": "<",
    "exactly": "==",
    "equal to": "==",
    "=": "==",
}
_COMPARATORS = "|".join(map(re.escape, [*_ALIASES, *_OPERATORS]))
_NUMBER = r"[+\-−]?(?:0|[1-9][0-9]{0,29})(?:\.[0-9]{1,30})?"
_QUERY = re.compile(
    r"(?:is|was) (?:the )?(?P<percentage>percentage (?:reported as|for|under) )?"
    r"""(?P<quote>['"])(?P<field>[\w][\w /&().,\-]{0,94}[\w)]|[\w])(?P=quote) """
    rf"(?P<operator>(?a:{_COMPARATORS})) (?P<threshold>{_NUMBER})(?: ?%| percent)\??",
    re.IGNORECASE,
)
# A priced row can have exactly one separate currency amount before its percentage.
_VALUE = re.compile(rf"(?:(?P<amount>[$£€]{_NUMBER}) )?(?P<value>{_NUMBER}) ?(?P<unit>%)?")
_DOTS = re.compile(r"^\.{3,} +")
_HEADING = re.compile(r"[A-Z][A-Z &/-]{0,63} \(%\)")
_TABLE_ROW = re.compile(rf"[A-Za-z][\w &/-]{{0,63}} {_NUMBER}")


@dataclass(frozen=True)
class Comparison:
    result: bool
    field: str
    operator: str
    value: str
    threshold: str
    page: int
    line: int


def _section_percent(lines: list[str], index: int) -> bool:
    """Only inherit a unit across a short, contiguous run of dotted numeric rows."""
    for j in range(index, max(-1, index - 6), -1):
        row = lines[j]
        if not _DOTS.match(row) or not _TABLE_ROW.fullmatch(_DOTS.sub("", row)):
            return False
        if j > 0 and _HEADING.fullmatch(lines[j - 1]):
            return True
    return False


def _compare(pages: list[list[str]], query: re.Match) -> Comparison | None:
    field = query["field"]
    # Count mentions before parsing so a conflicting or damaged row cannot disappear.
    mention = re.compile(rf"(?<!\w){re.escape(field)}(?!\w)", re.IGNORECASE)
    found = None
    for page, lines in enumerate(pages, start=1):
        for index, line in enumerate(lines):
            for _ in mention.finditer(line):
                if found is not None:
                    return None
                found = page, index
    if found is None:
        return None

    page, index = found
    lines = pages[page - 1]
    row = _DOTS.sub("", lines[index])
    prefix = re.match(
        rf"{re.escape(field)}(?P<unit> *\(%\))?(?: *[:=] *| *\.{{3,}} +| +)",
        row,
        re.IGNORECASE,
    )
    if not prefix or not (value := _VALUE.fullmatch(row[prefix.end() :])):
        return None
    if value["amount"] and not (query["percentage"] and value["unit"]):
        return None
    if not (value["unit"] or prefix["unit"] or _section_percent(lines, index)):
        return None
    op = query["operator"].lower()
    op = _ALIASES.get(op, op)
    number = value["value"].replace("−", "-")
    threshold = query["threshold"].replace("−", "-")
    decision = _OPERATORS[op](Decimal(number), Decimal(threshold))
    return Comparison(decision, field, op, number, threshold, page, index + 1)


def compare_percentages(request: DecisionRequest) -> dict[str, Comparison]:
    """Return only resolved questions. Leave missing names to the original scorer."""
    blocks = request.blocks
    if len(blocks) != 1 or blocks[0].type != "document" or blocks[0].mime_type != "application/pdf":
        return {}
    queries = {
        name: match
        for name, question in request.questions.items()
        if isinstance(question, Noul)
        and question.criteria is None
        and (match := _QUERY.fullmatch(" ".join(question.instructions.split())))
    }
    if not queries:
        return {}
    # media.decode validates PDF limits and emits a header, rendering and text per page.
    parts = decode(blocks)
    native = parts[2::3]
    if not native or len(parts) != 3 * len(native):
        return {}
    pages = []
    for text in native:
        if not isinstance(text, str) or not text.strip():
            return {}
        pages.append([" ".join(line.split()) for line in text.strip("\n").splitlines()])
    return {
        name: match
        for name, query in queries.items()
        if (match := _compare(pages, query)) is not None
    }
