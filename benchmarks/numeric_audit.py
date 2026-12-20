"""Reproduce native-text PDF percentage coverage and accuracy, optionally with a live model.

Run python benchmarks/numeric_audit.py. Original US data and selection are in
release_documents. For fresh US reports, use the same 2026-12-20 TreasuryDirect
snapshot (https://www.treasurydirect.gov/TA_WS/securities/auctioned?format=json).
Take the earliest auction per remaining CUSIP after 2026-04-02. Freeze the highRate,
highYield or highDiscountMargin field. The literal row labels include footnote 1.

UK Debt Management Office (https://www.dmo.gov.uk/publications/) press notices
use a different layout. Freeze the 32 auction results from the archived listing
04 Sep 2025 to 17 Mar 2026 and six additional conventional sales Jun–Sep 2026.
The reference yields were transcribed from the last column of the printed table
with Poppler pdftotext -layout, independently of MMev's PDFium extraction. The
index-linked notices have a different, multi-price layout. Count them separately.
The UK sample tests another publisher and makes no claim about pretraining dates.

One fixed-threshold target per original PDF. Synthetic boundary and unsupported
controls reuse those files, so never pool them with the primary accuracy counts.
Use --port to also measure model-only and combined accuracy including fallbacks.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

import release_documents as original
from flagship_data import checked

from mmev import media
from mmev.numeric import compare_percentages
from mmev.schema import DecisionRequest, Noul

# TreasuryDirect filename, CUSIP, field, reference percentage, PDF SHA-256
US = """\
R_20260407_2.pdf 91282CQJ3 yield 3.897 22eabcc8e58fcbf1f35c26ed6eb75df294bed0ce881cc2d384f7920de325799a
R_20260408_2.pdf 91282CPZ8 yield 4.282 924a58d151d82c663f231aab4f92fcc917ef91f6bd7b0941d722c97302069c3a
R_20260409_3.pdf 912810UR7 yield 4.876 cc54e68bc439ac592fc26c30c637dfea8a1d2d5e8ab8b06cce717b0c08863426
R_20260414_1.pdf 912797UE5 rate 3.560 4ae3ef152184c9faf95f2ab021be0a9509e6006192190825f0e61bbd1d00cc25
R_20260422_2.pdf 912810UT3 yield 4.883 26e3d307d932b9e21d3c46d869022ef1473bd1528262ddc2414340d816a16abc
R_20260423_3.pdf 91282CQP9 yield 1.367 7b1405fa621530e0ff0a30df75bfb3a26d043f0c70380ce000f7599c1a0f5e93
R_20260427_1.pdf 91282CQL8 yield 3.812 3a19710094b89fcb18af6081ef2fb5a4c3f63cb38a634a300027869a6b24d574
R_20260427_4.pdf 91282CQK0 yield 3.955 e5b696ae124c8861a5b4fc6fd6838e8beb331a8f1e13f2a9de0e7ca7ae74634a
R_20260428_1.pdf 91282CQM6 margin 0.103 fb5ef4abe77ddf535703149c10a41c006b87240dd5df35a1c5ddef886ae769f9
R_20260428_3.pdf 91282CQN4 yield 4.175 432c157628460dab3933503c071957943944fe30d1b8771404da5550bfcac34a
R_20260512_1.pdf 912797UX3 rate 3.650 a35f0420218842d85ac2bdcaad09d13fa531197c4e55bf412f19b01d5b6430b4
R_20260513_2.pdf 912810UU0 yield 5.046 b9e1e2129c3d2129467a4e08cac39d2a6e9393adfc4f98ca450fcfefed06238a
R_20260520_2.pdf 912810UV8 yield 5.122 f7a80605c0eaeb296590bb439777cb1ca5937e5353f0c3b891c1417f8bb43470
R_20260521_4.pdf 91282CPU9 yield 2.169 3dc05df770571993e182c3a63082f3b3c390bac50531e288ed0ea707d4ec7cc7
R_20260609_2.pdf 912797VF1 rate 3.750 564882b033f98e679880aac8942ab4b0de26a927a86a11e48178c467fe7b6790
R_20260622_1.pdf 912797TC1 rate 3.840 dff7cb3bc0416674713066bc517a2c769b202e0aa775fdb7c56f65b765bcb88a
R_20260707_1.pdf 912797VQ7 rate 3.860 43d366d055b33463eb31be5840c25c29968be9ec6a6f234f16f780fb48ded91e
R_20260713_1.pdf 912797VT1 rate 3.860 2154b55f4018650d05384a53e255fbe2c4e7bdd2ede9da7ce0422304725acd40
R_20260720_1.pdf 912797TM9 rate 3.835 35c0916eae2b84eb2eafca29557643ae9796267ceeed69f415428e342be295e0
R_20260723_3.pdf 91282CRE3 yield 2.438 938d7b935f57839c904d0a72ac41d0f22edfc2ca41238534ef3d224664613229
R_20260813_3.pdf 912810UW6 yield 5.216 9b497a28efb49558b7ffe065258d2783543fa5fcb00b6793677e5275a5e45b06
R_20260817_2.pdf 912797TV9 rate 3.780 ee0d2a5c7ccc5ebb65ba5ef9d5e5f01ba841eb3298aee7e7a645da957f4d12e3
R_20260819_2.pdf 912810UX4 yield 5.204 42cb68da39c8c91fb903db67f37a5504e7d0c03223e6604d45cc3aca17b14b24
R_20260820_3.pdf 912810US5 yield 2.973 e91a20b87febb004de2c0125aaea8032642e2c35cb9ccfcffd011d7f58e3e010
R_20260825_2.pdf 91282CRH6 yield 4.204 12e803b01512a74e322016723427a6b9aa54d0a923bfcbff42df3c6a1fa86bce
R_20260826_1.pdf 912797WH6 rate 3.750 9a4394fb12dd667121c587f9f0cce5f0084bac53d8b8a930b5a5eb2688072f9e
R_20260901_2.pdf 912797WA1 rate 3.980 e52719623c6104458220988773e9b1202d48697e3aae19ac3283480b83f4f590
R_20260902_1.pdf 912797WN3 rate 3.855 3557e810d67540e82100951d37f31eb16876a2818986fc44e9d3db818f91fdc4
R_20260909_1.pdf 912797WP8 rate 3.895 3a6c4158e028b7fbdd3b3ea96d1989ac15a121e0e73bca4deed9e6428fdaf9f5
R_20260914_1.pdf 912797UD7 rate 4.060 18cd295335765531689f63d56152f482448abc621d2a34224ab7db06b8e2bce8
R_20260916_1.pdf 912797WQ6 rate 4.030 8dbd99d6ab1b5f045bbb13d6ec881fbd49fde1c0be5cdc4243177ff26f9861f0
R_20260921_1.pdf 912797WL7 rate 4.155 f2603715459b9beb8ea914d0e952a457f0669be8a2768ecc1eebe996702f3b8a
R_20261007_1.pdf 912797WY9 rate 4.105 60cc3ee2dd7acf43dca63ef428199a199e7b2606bbe43480e2f842fb4e6cd1a5
R_20261014_1.pdf 912797WZ6 rate 4.195 8cf212339e4eb29eb8f948654e40ec01aefc04cc630bdd713a5b6eab305eef63
R_20261019_1.pdf 912797WV5 high 4.220 b1474e90a26986f4bb837cd031f87781308724a03729508b6a26fb6a99feae93
R_20261021_1.pdf 912797XA0 high 4.155 dd96e61005f552ae425fd209fa4610b452705d3dd751b53eb73f3efc3735179c
R_20261026_3.pdf 91282CRU7 high 4.708 980a0498131d8ea2ef1d88f2c8562f57107a0ca06d84a0a2e02f759903631db1
R_20261027_3.pdf 91282CRT0 high 4.845 02bd32b8418db03620415cd34b06b622561f3e2653c6bc0206f8b8e5575a504a
R_20261110_1.pdf 91282CRX1 high 5.020 b1c8110e41cf326f0770004764d935fc46d9c8e8a8cd9176180aca66f56596be
R_20261112_4.pdf 912810UY2 high 5.441 88a69689050a5e1bfd5bf29de3fc84d41d839ebd973e72bda12c676e89ee5a9c
R_20261118_2.pdf 912810UZ9 high 5.459 edca6797faaef5f6e6d76880317c61829a85d0a89fc8bf3f5d9cba8cbe54cd6d
R_20261123_3.pdf 91282CRY9 high 4.700 29b7a8e910444cfa1c13da19f42c7cd723b5f08539228a4628afb0c73ca6dcad
R_20261124_2.pdf 912797XC6 high 4.365 62157d8516d7d845bf710997248454b8553789c2022cea34288d6e8cf968dc11
"""
# DMO media path, table layout, reference yield percentage, PDF SHA-256
UK = """\
lkvb4qdw/pr170326.pdf high 4.224 ad0fd0d4a818a49f0bd3183c898c5ba00df1c44e4d76b8b3d658b35786e29234
ujpotft2/pr120326.pdf striking 2.019 a68afedd3b572cbf36c651a6118e437891157d85d7ee18b8f507fc7fbd9c3f49
jiypkdvj/050326conventional.pdf high 3.805 5d8cb6d0d2cf309038717dd09de79fef03b5ef1095996a2617f38e5964761a29
sliizlie/240226conventional.pdf high 4.073 4429b2bfdc6d26c2f68a9b2f7f4c418a7d302a8edfc689becba984230f638e65
1xlilxay/100226conventional.pdf high 3.999 4bc8aa4ccaca3c3d7e5c254e13c1d4c42b6c4df95ef7fdeea19ace9770942634
hthni2zx/030226conventional.pdf high 4.582 0ad1e509334856382de59abe485b36071e131a8137991edbb079f79ce1a42b98
bkgnwkbr/270126conventional.pdf high 4.293 1ae5ea613f89a34a49ea5d84e97d9491012662cc8499eb9e980cfcde3a83833d
44sfftuv/210126conventional.pdf high 3.813 2d093cbe38eff46ca76870d8a1d5378b8aac9c131f11fd2e15e4047be141009c
zbndzsmd/140126conventional.pdf high 4.452 042edb78d8972d2f55a317feef2337e06ae26b5c42c8d0db3aa6e8526515975e
jxmbgjgq/130126index.pdf striking 1.432 6aa53367b079593d8dbe11ca8b51f580848073d4ef147970762edfbc37691ce0
tm2e0gzo/070126conventional.pdf high 3.976 b738c818982ac0a659b54ddc474082c2c0deb2ff0c54dcf044cf6abe22fd6cb2
2qrjpho3/161225conventional.pdf high 4.091 e98c24271b8b93a2c8e6df731104584e224a19e53a1156ed7831f98030b16917
mu2kptfo/101225conventional.pdf high 4.611 791ab1a465c345bd784aad231f4dcba0dcd61fd3f6d950b6e912cc27c14a3d82
e5mjl3d0/031225conventional.pdf high 3.850 ac25639c5ea6cad3041a705ab6310cf9807cabc6ec4b60221b271a0324bb2736
fjljkokd/021225index.pdf striking 0.949 6c69e6e99944a529fbaa15710b42319eb5ab907ac3d7b929343155b268683641
t0lagozz/251125conventional.pdf high 4.082 ffe6d669afc1674127a69b8b5c1df6d8ab643284cfac77099d0a5de9735b2d62
uwalzlpo/191125conventional.pdf high 4.603 dff0973bba2f06fd4b822cc19a2a26cb651926fc4a6b2d1db23c52ef1c910cf5
0gnpl3f4/041125conventional.pdf high 3.841 8e8b79d2d980e4376db9c556b89f63500a159189770f48d5e580d465042b33e7
5p0ngoim/291025conventional.pdf high 4.187 3e2a0565d14dcc224c07205400781d1da2b65f5abb03daf7db33095f85eb715b
kj3db1qm/281025index.pdf striking 1.571 15a4b053ff324192da4b2ad43e51917ced11e43f65cece714e322b59e95d7da8
1oqh0ne1/231025conventional.pdf high 3.997 ab35283c922a6634abecf15ad5c38aacd315b5385f8f737a38f0d60adb700eae
toslvx4y/pr211025.pdf high 5.288 14494ff1d9ff705709691ac673f45391dd031cbf02df9b2e83f49a86a7864af7
ojllujbn/151025index.pdf striking 0.889 e3e5f2c571f82073305f71c73dc392c95c8407cb1f3570b293f742eff8fa85ea
k2mn4xgh/081025conventional.pdf high 4.089 081db0070805127733136625cd45b5b391a3799554c44f783389b3ef6b84f2f2
mgxf3p0b/021025conventional.pdf high 4.765 25e5a4571f1ee976db2d0520b4cf94f8df0406030f28b00b9b4e8e3beec50be7
otnnzx1w/011025index.pdf striking 1.673 616b899716162f51b30035a3cb4e843cf416900a43672d07d466536b0e9b20ad
lhhhmg2z/240925conventional.pdf high 4.091 c84516c0ad9b510d00bc5677b7a15b4260b9083fa14ab588ee5ec37ea1886927
hyvbpwgq/230925conventional.pdf high 5.467 ea8532a29e1bd96a56696ab9e45d860ab07601bd17cf904be9f98567f5ddd36b
vkxkuhpp/160925conventional.pdf high 5.043 add084185aa30c6b28999cb2bfdc9bcb1d745b199cff068cf0f8efa3957d0e4d
ysihctw0/100925conventional.pdf high 4.204 350ae929f8dcc0332ff99b91cd61c0adac34fe009c78ce270588316ba60c9fc7
veepfpn4/090925conventional.pdf high 5.287 5b7ff132f454e1564611f339026308deb64c977de9fe3102b1688e9d7a453b97
tsdgbcws/040925index.pdf striking 2.412 06c4fa6c008ad05060ed76517f2854b75debbe8ef4847ed46a32e7a9efa8d331
04kp4vcs/100926conventional.pdf high 4.783 5de7bec5cd3856765752570cd5cc20e8f0de6892a2fe8cf6b10a6c7d5d431a12
2yxhbbui/110626conventional.pdf high 4.417 74aed2e8bc13fb4845db96133861da57c1f79e45113fc27d64c8b0df7ffad9f2
h4nbxuju/pr070726conventional.pdf high 4.515 28d808ad8524c7e1c3721fd9e27cde0534a37ebe79b0a64326798c3a8c4365e8
uoxnltg1/220926conventional.pdf high 4.840 b1636d017be7cdf912766695ec83dd3886881152517722e9aa83e39e01ddfcdb
pfmptdeu/280726conventional.pdf high 4.087 1e5027d2ffa7ef9a5e6f5598d684ca36cc7f3044b413982561ead9a9cbaf9b6d
paso11nr/230726conventional.pdf high 5.718 306a0704f31ef2caeb60c243157dc279532ff102af59f8102a0f9ff25368f54a
"""
FIELDS = {
    "high": "High1",
    "rate": "High Rate 1",
    "yield": "High Yield 1",
    "margin": "High Discount Margin 1",
}


def download(folder: Path, base: str, name: str, digest: str):
    path = folder / Path(name).name
    if not path.exists():
        with urlopen(base + name, timeout=30) as response:
            content = response.read(2_000_001)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {name}")
        path.write_bytes(content)
    return media(checked(path, digest))


def panels(root):
    # Preserve the original question and its paired unsupported classification.
    prior = {row.split()[1]: row.split()[3] for row in original.RECORDS.splitlines()}
    for item in original.build(root):
        value = prior[item.group.removeprefix("treasury-")]
        yield (
            "prior_us",
            item.group,
            item.example.request,
            "Allotted at High",
            value,
            bool(item.example.targets["verify"][1]),
        )
    folder = root / "numeric"
    folder.mkdir(parents=True, exist_ok=True)
    for line in US.splitlines():
        name, cusip, code, value, checksum = line.split()
        field = FIELDS[code]
        pdf = download(folder, original.BASE, name, checksum)
        question = Noul(instructions=f"Is '{field}' below 4%?")
        request = DecisionRequest(input=pdf, questions={"verify": question})
        yield "fresh_us", f"treasury-{cusip}", request, field, value, Decimal(value) < 4
    for line in UK.splitlines():
        name, code, value, checksum = line.split()
        pdf = download(folder, "https://www.dmo.gov.uk/media/", name, checksum)
        field = "Highest Accepted" if code == "high" else "Striking Price"
        question = Noul(instructions=f'Was the percentage for "{field}" above 4.25%?')
        request = DecisionRequest(input=pdf, questions={"verify": question})
        cohort = "uk_conventional" if code == "high" else "uk_index_linked"
        yield cohort, name, request, field, value, Decimal(value) > Decimal("4.25")


def audit(root: Path):
    seen, sources = set(), set()
    results = defaultdict(list)
    for cohort, key, request, field, value, target in panels(root):
        fingerprint = hashlib.sha256(request.blocks[0].data.encode()).digest()
        if key in seen or fingerprint in sources:
            raise ValueError("Duplicate document or group")
        seen.add(key)
        sources.add(fingerprint)
        questions = {
            **request.questions,
            "equal": Noul(instructions=f"Is the percentage for '{field}' at least {value}%?"),
            "strict": Noul(instructions=f"Is the percentage for '{field}' above {value}%?"),
            "absent": Noul(instructions="Is 'Unlisted field xyz' above 1%?"),
            "unit": Noul(instructions=f"Is '{field}' above 5 basis points?"),
        }
        matched = compare_percentages(request.model_copy(update={"questions": questions}))
        verify = matched.get("verify")
        unexpected = set(matched) - {"verify", "equal", "strict"}
        results[cohort].append(
            {
                "group": key,
                "reference_percent": value,
                "target": target,
                "prediction": verify.result if verify else None,
                "observed_percent": verify.value if verify else None,
                "boundary_resolved": sum(k in matched for k in ("equal", "strict")),
                "boundary_correct": sum(
                    k in matched and matched[k].result == y
                    for k, y in (("equal", True), ("strict", False))
                ),
                "unsupported": len(questions) - 3,
                "false_accepts": sorted(unexpected),
            }
        )

    summary = {}
    for name, rows in results.items():
        answered = [row for row in rows if row["prediction"] is not None]
        correct = sum(row["target"] == row["prediction"] for row in answered)
        summary[name] = {
            "pdfs": len(rows),
            "positive": sum(row["target"] for row in rows),
            "answered": len(answered),
            "deferred": len(rows) - len(answered),
            "coverage": len(answered) / len(rows),
            "correct": correct,
            "accuracy_when_answered": correct / len(answered) if answered else None,
            "exact_values": sum(
                Decimal(row["reference_percent"]) == Decimal(row["observed_percent"])
                for row in answered
            ),
            "controls": {
                "boundary_total": 2 * len(rows),
                "boundary_answered": sum(r["boundary_resolved"] for r in rows),
                "boundary_correct": sum(r["boundary_correct"] for r in rows),
                "unsupported": sum(r["unsupported"] for r in rows),
                "false_accepts": sum(len(r["false_accepts"]) for r in rows),
            },
        }
    return {"summary": summary, "records": results}


def live(root, port):
    """One inference per file. Validate the independently computed result and provenance."""
    from mmev.audit import LocalServer
    from mmev.schema import Result

    server = LocalServer(port)
    initial = server.info()
    by_source = defaultdict(
        lambda: dict(n=0, model_correct=0, combined_correct=0, calculated=0, deferred_correct=0)
    )
    for i, (cohort, _, request, field, value, target) in enumerate(panels(root), 1):
        result = Result.model_validate(
            server._call("/v1/decisions?compare_pdf_percentages=true", request)
        )
        answer = result.answers["verify"]
        calculated = answer.calculation
        expected = compare_percentages(request).get("verify")
        if bool(calculated) != bool(expected) or (
            calculated
            and (
                calculated.field != field
                or Decimal(calculated.value) != Decimal(value)
                or answer.noul != float(expected.result)
            )
        ):
            raise ValueError("Live calculation does not match the field and rule")
        base = calculated.model_noul if calculated else answer.noul
        row = by_source[cohort]
        row["n"] += 1
        row["model_correct"] += (base > 0.5) == target
        row["combined_correct"] += (answer.noul > 0.5) == target
        row["calculated"] += calculated is not None
        row["deferred_correct"] += calculated is None and (answer.noul > 0.5) == target
        if i % 20 == 0:
            print("PDF", i, flush=True)
    if server.info() != initial:
        raise ValueError("Running checkpoint changed during the audit")
    return dict(head_sha256=initial["head_sha256"], sources=dict(by_source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".local"))
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--summary", type=Path, help="Optional aggregate report without document IDs"
    )
    args = parser.parse_args()
    report = audit(args.root)
    if args.port:
        report["live"] = live(args.root, args.port)
    output = args.root / "numeric/report.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.summary:
        args.summary.parent.mkdir(exist_ok=True, parents=True)
        aggregate = {k: v for k, v in report.items() if k != "records"}
        with args.summary.open("x", encoding="utf-8") as file:
            json.dump(aggregate, file, indent=2, allow_nan=False)
            file.write("\n")
    print(json.dumps(report["summary"], indent=2))
