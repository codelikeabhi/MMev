"""Check panel integrity and label isolation without downloading benchmark data."""

import base64
import hashlib
import json
from collections import Counter

import pypdfium2 as pdfium
import pytest

from benchmarks import document_panel as panel


def test_id_hash_and_normalized_duplicate_exclusions():
    rows = [
        ("used by group", 0),
        ("Used by HASH", 0),
        ("Accented & punctuated!", 1),
        ("New item", 0),
        ("new-item!", 1),
        ("Unrelated", 1),
    ]
    groups = {"trec/test/0"}
    hashes = {hashlib.sha256(b"used by hash").hexdigest()}
    seen = {panel._key("Ａccented &amp; Punctuated")}
    sample = panel._select("trec", rows, groups, hashes, seen, count=2)
    assert {panel._key(row[1]) for row in sample} == {
        panel._key("New item"),
        panel._key("Unrelated"),
    }
    with pytest.raises(ValueError, match="Not enough disjoint"):
        panel._select("trec", rows, groups, hashes, seen, count=1)


def test_stratification_and_exhausted_class():
    rows = [(f"unique row {i}", i % 2) for i in range(45)] + [("rare label", 2)]
    first = panel._select("sst5", rows, set(), set(), set(), count=13)
    assert first == panel._select("sst5", rows, set(), set(), set(), count=13)
    assert Counter(row[2] for row in first) == {0: 6, 1: 6, 2: 1}


@pytest.mark.parametrize("text", ["", "Ångström", "X" * 481])
def test_unsupported_rendering_excluded(text):
    with pytest.raises(ValueError, match="Not enough disjoint"):
        panel._select("sst5", [(text, 0)], set(), set(), set(), count=1)


def test_single_image_pdf_does_not_encode_answer_in_request():
    topic = dict(type="choice", instructions="Which topic?", criteria=dict.fromkeys(panel.TOPICS))
    templates = {
        **{f"is_{k}": dict(type="noul", instructions=f"Is the topic {k}?") for k in panel.TOPICS},
        "topic": topic,
    }
    args = ("agnews", "agnews/test/1", "A sample article.")
    a = panel._example(*args, "sports", templates)
    b = panel._example(*args, "world", templates)
    assert a.request == b.request
    assert a.targets["topic"] != b.targets["topic"]
    assert len(a.targets) == 3
    for name, label in a.targets.items():
        if name.startswith("is_"):
            assert label[1] == (name == "is_sports")
    assert len(a.request.blocks) == 1
    pdf = a.request.blocks[0]
    assert pdf.type == "document"
    with pdfium.PdfDocument(base64.b64decode(pdf.data)) as document:
        assert len(document) == 1
        info = document.get_metadata_dict()
        assert not any(info[key] for key in ("Title", "Subject", "Author", "Keywords"))
        assert document[0].get_textpage().count_chars() == 0


def test_digest_checked_before_reading_source(tmp_path):
    folder = tmp_path / "external"
    folder.mkdir()
    (folder / "TREC_10.label").write_text("untrusted label text")
    with pytest.raises(ValueError, match="Unexpected source bytes"):
        list(panel._records(tmp_path, "trec", test=True))


def test_prior_wrapped_text_and_training_sources_excluded(monkeypatch, tmp_path):
    def fixture(suite, *_):
        return json.dumps(
            {
                "_meta": {"group_id": suite, "text_sha256": suite, "variant": "excluded"},
                "state": [{"message": {"content": "wrapped " + suite}}],
            }
        ).encode()

    monkeypatch.setattr(panel, "pinned_data", fixture)
    monkeypatch.setattr(panel, "_records", lambda root, family, test: [(f"train {family}", 1)])
    groups, hashes, seen, _ = panel._exclude(tmp_path)
    assert groups == hashes == {"decision-v2-" + s for s in panel.KEV_SPLITS}
    assert all(
        panel._key("wrapped " + s) in seen
        for s in [*groups, "kev-transfer-test", "kev-transfer-dev"]
    )
    assert all(panel._key("train " + family) in seen for family in panel.FILES)
