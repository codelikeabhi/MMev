"""Exercise native page text through the same PDFium decoder used in inference."""

import base64

import pytest

from mmev.numeric import Comparison, compare_percentages
from mmev.schema import Choice, DecisionRequest, Media, Noul, Text


def pdf(*pages):
    """Write a minimal standard-font PDF from lines of ASCII fixture text."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for lines in pages:
        content = "BT /F1 12 Tf 20 300 Td 18 TL\n"
        for line in lines.splitlines():
            escaped = line.replace("(", r"\(").replace(")", r"\)")
            content += f"({escaped}) Tj T*\n"
        content += "ET\n"
        objects.extend(
            [
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 480 340] "
                "/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {len(objects) + 2} 0 R >>",
                f"<< /Length {len(content)} >>\nstream\n{content}endstream",
            ]
        )
    body = "%PDF-1.4\n"
    table = f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    for n, obj in enumerate(objects, 1):
        table += f"{len(body):010d} 00000 n \n"
        body += f"{n} 0 obj\n{obj}\nendobj\n"
    tail = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    payload = base64.b64encode((body + table + tail).encode("ascii")).decode()
    return Media(type="document", mime_type="application/pdf", data=payload)


QUESTION = "Is 'Retention' at least 50%?"


def resolve(document, instruction=QUESTION):
    request = DecisionRequest(input=document, questions={"q": Noul(instructions=instruction)})
    return compare_percentages(request)


def test_precision_and_page_provenance():
    document = pdf("Cover", "Table\nRetention: 49.99999999999999999%")
    assert resolve(document) == {
        "q": Comparison(False, "Retention", ">=", "49.99999999999999999", "50", 2, 2)
    }


@pytest.mark.parametrize(
    "op, expected",
    [
        ("at most", True),
        ("at least", True),
        ("equal to", True),
        ("more than", False),
        ("less than", False),
        ("above", False),
        ("<", False),
        ("<=", True),
        ("≥", True),
        ("==", True),
        (">", False),
    ],
)
def test_equality_boundary(op, expected):
    response = resolve(pdf("Change = -2.50 %"), f'Was "change" {op} -2.5 percent?')
    assert response["q"].result is expected


def test_quoted_field_and_one_percentage_next_to_amount():
    document = pdf("Revenue $5.25 8.20%")
    assert resolve(document, "Was the percentage for 'Revenue' above 8%?")["q"].result
    assert not resolve(document, "Was 'Revenue' above 8%?")


def test_conditional_unit_inheritance():
    table = pdf("RETENTION RATES (%)\n..... Paid 70\n..... Trial 23.01")
    result = resolve(table, "Is the percentage reported as 'Trial' under 30%?")
    assert result["q"].value == "23.01"
    assert result["q"].result


@pytest.mark.parametrize("line", ["Retention (%) 55", "Retention ........ 55%"])
def test_row_units_and_leaders(line):
    assert resolve(pdf(line))["q"].result


@pytest.mark.parametrize(
    "pages",
    [
        ("Retention 55%\nRetention 30%",),
        ("Retention 55%", "Retention unavailable"),
        ("Retention 55%", "Retention 55%"),
        ("Retention 55%", ""),
        ("Retention 55% 90%",),
        ("Retention 49-51%",),
        ("Retention >55%",),
        ("Retention 55",),
        ("Retention 0.55",),
        ("Retention 5500 bps",),
        ("Retention 5,500%",),
        ("Retention ....5%",),
        ("Retention 55% expected",),
        ("Net retention 55%",),
        ("Retention 2021 55%",),
        ("RATES ($)\n..... Retention 55",),
        ("RATES (%)\nTotal ($)\n..... Retention 55",),
        ("RATES (%)\n..... Retention $55",),
        ("RATES (%)", "..... Retention 55"),
    ],
)
def test_ambiguous_missing_or_untyped_field_defers(pages):
    assert resolve(pdf(*pages)) == {}


@pytest.mark.parametrize(
    "instruction",
    [
        "Is Retention at least 50%?",
        "Is 'Retention' at least 50?",
        "Is 'Retention' above 50% or below 10%?",
        "Is 'Retention' not above 50%?",
        "Is 'Retention' approximately 50%?",
        "Was 'Retention' at least 50% last month?",
        "Was 'Retention' above 5e1%?",
        "Was 'Retention' at leaſt 5%?",
    ],
)
def test_unrecognized_instruction_defers(instruction):
    assert resolve(pdf("Retention 55%"), instruction) == {}


def test_mixed_questions_keep_overrides_and_other_types_for_model():
    request = DecisionRequest(
        input=pdf("Retention 55%"),
        questions={
            "yes": Noul(instructions=QUESTION),
            "custom": Noul(
                instructions=QUESTION,
                criteria={
                    "true_description": "Below 50%",
                    "false_description": "At least 50%",
                },
            ),
            "choose": Choice(instructions=QUESTION, criteria={"Y": None, "N": None}),
        },
    )
    assert list(compare_percentages(request)) == ["yes"]
    assert resolve("Retention 55%") == {}
    assert resolve([request.input, Text(text="Retention 40%")]) == {}
    assert resolve([request.input, request.input]) == {}


def test_calculations_opt_in_python_and_http():
    from fastapi.testclient import TestClient

    from mmev import MMev
    from mmev.server import create_app

    model = MMev.from_scorer(
        "test", lambda parts, q: {"false": 0.0, "true": 1.0}, modalities=["document"]
    )
    request = DecisionRequest(
        input=pdf("Retention 49.99%"),
        questions={
            "retention": Noul(instructions=QUESTION),
            "unresolved": Noul(instructions="Is 'Discount' above 10%?"),
        },
    )
    baseline = model.predict(request)
    assert baseline.answers["retention"].noul > 0.5
    assert "calculation" not in baseline.answers["retention"].model_dump()
    expected = model.decide(
        input=request.input, questions=request.questions, compare_pdf_percentages=True
    )
    assert expected.answers["retention"].noul == 0.0
    calc = expected.answers["retention"].calculation
    assert calc.model_noul == baseline.answers["retention"].noul
    assert (calc.page, calc.line, calc.value, calc.threshold, calc.operator) == (
        1,
        1,
        "49.99",
        "50",
        ">=",
    )
    assert expected.answers["unresolved"] == baseline.answers["unresolved"]
    with TestClient(create_app(model)) as client:
        assert client.get("/v1/models?include_question=true").json()["pdf_calculations"]
        for query, result in (("", baseline), ("?compare_pdf_percentages=true", expected)):
            response = client.post("/v1/decisions" + query, json=request.model_dump())
            assert response.status_code == 200
            assert response.json() == result.model_dump(mode="json")
