"""Matched first-page views of arXiv v1 submissions announced in August 2026.

For each of cs.CL, cs.CV, cs.RO and cs.SD take the first ten eligible primary
submissions in https://arxiv.org/list/cs.CL/2026-08?show=50 (replace cs.CL
with each category). Accept papers up to 6,000,000 bytes with a verifiable v1
stamp dated May 2026 or later and at least 600 characters on the cropped
first page. The primary subject comes from the listing and is independently
checked against the stamp. A paper can also be cross-listed.

The two views share a paper ID. Count each paper once for paired statistics.
The submission dates postdate the frozen Gemma 4 checkpoint. Its training
data may include related work or earlier copies of these manuscripts.
Only metadata and checksums are distributed. Each paper's abstract, author
credits and license are at https://arxiv.org/abs/<id>v1. Keep files local.
"""

import hashlib
import re
import time
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen

import pypdfium2 as pdfium

SUBJECTS = {
    "CL": "Computation and Language",
    "CV": "Computer Vision and Pattern Recognition",
    "RO": "Robotics",
    "SD": "Sound",
}
MARGIN = 45  # Points from the left, including the full vertical arXiv category stamp.
LIMIT = 6_000_000
# Primary subject, August arXiv identifier, version 1 date from the PDF, SHA-256.
PAPERS = (
    (
        "CL",
        "2608.00004",
        "29 May 2026",
        "17e69aabc6e26e8bd08706ec936faba293e214446d73bb8bfc5b9146c5935025",
    ),
    (
        "CL",
        "2608.00005",
        "4 Jun 2026",
        "bdf9b33fcc10c64ab0868ca0983cf6fa5ef1c9b9c0a98f7bda09fbaf860258d1",
    ),
    (
        "CL",
        "2608.00007",
        "10 Jun 2026",
        "20461b428ef18bff9aca09450fc634389d1a7439aadc4d037a44c3d66b477b46",
    ),
    (
        "CL",
        "2608.00009",
        "16 Jun 2026",
        "b5e086e5b6778a2f1f53e43c63ca823bda58c9ad71e6fa21e79dc233fd06cdad",
    ),
    (
        "CL",
        "2608.00011",
        "19 Jun 2026",
        "ae5c9289925256ef48902d74ffce3ebb4ccdf5faaef966cc4589197a927e7731",
    ),
    (
        "CL",
        "2608.00012",
        "24 Jun 2026",
        "32fca40719ecf7011d2f19708a45bd022b3e81960c77f19994c4a1c08e23d051",
    ),
    (
        "CL",
        "2608.00013",
        "24 Jun 2026",
        "81931d993afbbb97af791d5e07fc12164a38b48fff369a1285cd13191d51f36e",
    ),
    (
        "CL",
        "2608.00023",
        "9 Jul 2026",
        "4a22e1c7749e53dbf7473f2e2f0aed48b1d6778d41204293a393f7f13118e80b",
    ),
    (
        "CL",
        "2608.00024",
        "10 Jul 2026",
        "4faba90d31b4dfa930c17f369f7e8a763ae1022c508d1e984ad26a4b44d33f45",
    ),
    (
        "CL",
        "2608.00030",
        "15 Jul 2026",
        "eb569156e7bccff3ac5c2b5f99c418ffa98b5cf1f10f56d748d22349ceb77a28",
    ),
    (
        "CV",
        "2608.00060",
        "27 Jul 2026",
        "7140d1e0f6a30f124f5540d19c671be4dac2719cfae8d1e278f5aae7257ce9c4",
    ),
    (
        "CV",
        "2608.00066",
        "29 Jul 2026",
        "cb241207988f37f082b30332076b7a44c20bc1894e7a1dc3d62215ee0d58ba3b",
    ),
    (
        "CV",
        "2608.00071",
        "29 Jul 2026",
        "9557b674af896ee53d3bcbb92c3cd7a47d17ca6c84b5831e96e42675311bf1a0",
    ),
    (
        "CV",
        "2608.00072",
        "29 Jul 2026",
        "501b2efe92e2e5f4f6b561bb68e9a2e91541cb88fa3538701e14ab0c48edbbc2",
    ),
    (
        "CV",
        "2608.00073",
        "29 Jul 2026",
        "f47a432e0eae152f40eebb61f493a12262ea3accc9c95844445f6981d39fe9ee",
    ),
    (
        "CV",
        "2608.00076",
        "29 Jul 2026",
        "56ed8edb9478fbe4ed7d4603f7e3df534fdd7122949fc846882aa2606f7df0b7",
    ),
    (
        "CV",
        "2608.00077",
        "29 Jul 2026",
        "cad6af52c4d721b4487c01c4483af96cdb5277529973b19df7faffb91dc85270",
    ),
    (
        "CV",
        "2608.00078",
        "29 Jul 2026",
        "2584064b5a66e6da77dc89691c032e122f830fc2eac776cd25fd1c045f63061b",
    ),
    (
        "CV",
        "2608.00079",
        "29 Jul 2026",
        "bea501573e9dcd56a0836bd5e7e59b7fe398e2ebe669c8b99fa879407581ac12",
    ),
    (
        "CV",
        "2608.00084",
        "29 Jul 2026",
        "454995dad77cbc318a1fedcd3e11b9ee5b4e28778b1cdd819e6a0a63cf352f6a",
    ),
    (
        "RO",
        "2608.00113",
        "31 Jul 2026",
        "0082773d7aa3b1d2169c2fd0dd45f702e3a54cdfab160aaee1f2e446b3e68a79",
    ),
    (
        "RO",
        "2608.00208",
        "31 Jul 2026",
        "cae2d99833edf53f188a5027dbad444e0bf36034216b23c274810b64fdcb5ae6",
    ),
    (
        "RO",
        "2608.00263",
        "31 Jul 2026",
        "a7e3d5dc1ffb9c7a25a0c9eb7e1da7fb04d88923e950bde0f53e32a827355df5",
    ),
    (
        "RO",
        "2608.00284",
        "31 Jul 2026",
        "ae5e3d9b585b7eec627075fd9f931af11dbf3e9ccbeeb3d023cbd99c6200bf4e",
    ),
    (
        "RO",
        "2608.00322",
        "31 Jul 2026",
        "1300a499c55be50878e485cc9c9926f6a1addc6e6aca69a9970543053844841a",
    ),
    (
        "RO",
        "2608.00337",
        "31 Jul 2026",
        "c2976b1198f07fccdba57ecd16c88fcae1a0fbbfcd54ed85d23ed07f7a450748",
    ),
    (
        "RO",
        "2608.00391",
        "1 Aug 2026",
        "3f3c5b44b492311765878959f88913bc8eae67edb13cfe4e9ad620100ca75deb",
    ),
    (
        "RO",
        "2608.00484",
        "1 Aug 2026",
        "8b666b72bb28e848cd1d80bd28d23c9ba111d2754449e766a897e698feb5710d",
    ),
    (
        "RO",
        "2608.00500",
        "1 Aug 2026",
        "83133bc21622b9faa239ef9ca88f4278354ee7c52369afdbbda5b521c234ce5d",
    ),
    (
        "RO",
        "2608.00547",
        "1 Aug 2026",
        "a52a962354879fb0d325ff2aa0d93ec1caea5b49ea29aa3f8cdf0ebee2e6fbca",
    ),
    (
        "SD",
        "2608.00493",
        "1 Aug 2026",
        "a438b9ade661bced5706427f154b56c1272390bb479426132ddc2a24e4e4bee5",
    ),
    (
        "SD",
        "2608.00545",
        "1 Aug 2026",
        "4b063dd7e94f3151f3de8d144f054ffc7c2504154f789c77e1fd480e86c143b0",
    ),
    (
        "SD",
        "2608.00576",
        "1 Aug 2026",
        "2f8f19e9b57dcbe431e35520b2a81a48cfd35eb4436e83165b5f046a52ee61f9",
    ),
    (
        "SD",
        "2608.00803",
        "1 Aug 2026",
        "a4c2cb58dd399646ae25af73d2cd0ff9050dbaa7bbbd9917471d341ec3024349",
    ),
    (
        "SD",
        "2608.00875",
        "1 Aug 2026",
        "32ac41ab47f3eafa622431268ebec65bad68eb879665f0325c441875bce707cf",
    ),
    (
        "SD",
        "2608.01093",
        "2 Aug 2026",
        "556b7665774b1d1504207762147d06a79559616e35b9e672f054639d912c0ecc",
    ),
    (
        "SD",
        "2608.01119",
        "2 Aug 2026",
        "173bf07303a8f820722067d13114823c908ea3e29080b468a66654bb433b5250",
    ),
    (
        "SD",
        "2608.01783",
        "3 Aug 2026",
        "e933097f8ad76b1c0422be2331b31aa63297b59cff3d1e067a772f02773d2b15",
    ),
    (
        "SD",
        "2608.01920",
        "3 Aug 2026",
        "d869a7cd777a45a0c547a1f01eea49ce53ccf3f8c6a34181b8d4919e4dcb8b86",
    ),
    (
        "SD",
        "2608.02673",
        "2 Aug 2026",
        "460f695de9b5fe42d1e853562ae8c932a37b4574ccae3a5c92b9f2ab971a5340",
    ),
)


def _source(cache, paper, expected):
    path = cache / (paper + ".pdf")
    if path.exists():
        data = path.read_bytes()
    else:
        # Use the dedicated machine-access host and fetch one paper at a time.
        time.sleep(1)
        request = Request(
            "https://export.arxiv.org/pdf/" + paper,
            headers={"User-Agent": "MMev/0.5 (https://github.com/codelikeabhi/MMev)"},
        )
        with urlopen(request, timeout=60) as response:
            data = response.read(LIMIT + 1)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected arXiv version or PDF digest for {paper}")
    if not path.exists():
        path.write_bytes(data)
    return data


def _views(data, cache, paper, subject, date):
    """Remove label-bearing margins before extracting text or rendering pixels."""
    text_path = cache / (paper + "-page.txt")
    pdf_path = cache / (paper + "-page.pdf")
    with (
        pdfium.PdfDocument(data) as doc,
        closing(doc[0]) as page,
        closing(page.get_textpage()) as text_page,
    ):
        stamp = f"arXiv:{paper} [cs.{subject}] {date}"
        full = " ".join(text_page.get_text_bounded().split())
        if stamp not in full:
            raise ValueError(f"Unverified submission metadata for {paper}")
        text = text_page.get_text_bounded(left=MARGIN)
        if len(text) < 600 or paper in text or re.search(r"\bcs\.[A-Z]{2}\b", text):
            raise ValueError(f"Insufficient text or exposed category in {paper}")
        text_path.write_text(text.replace("\r\n", "\n"), encoding="utf-8")
        with closing(page.render(scale=2, crop=(MARGIN, 0, 0, 0))) as bitmap:
            # Rebuild a single image-only page. No hidden text, filename title,
            # original document metadata or annotations can reach inference.
            bitmap.to_pil().convert("RGB").save(
                pdf_path, resolution=144, quality=95, title="", creationDate=None, modDate=None
            )
    return [("arXiv · PDF", pdf_path.name), ("arXiv · text", text_path.name)]


def build(cache: Path) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for subject, identifier, date, digest in PAPERS:
        paper = identifier + "v1"
        data = _source(cache, paper, digest)
        for source, filename in _views(data, cache, paper, subject, date):
            rows.append(
                {
                    "source": source,
                    "id": paper,
                    "files": [filename],
                    "questions": {
                        "classify": {
                            "type": "choice",
                            "instructions": "What is the primary research subject of this paper?",
                            "criteria": dict.fromkeys(SUBJECTS.values()),
                            "label": SUBJECTS[subject],
                        }
                    },
                }
            )
    return rows
