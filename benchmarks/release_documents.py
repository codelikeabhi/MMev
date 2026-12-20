"""Audit on original US Treasury auction results, two questions per CUSIP.

Source: https://www.treasurydirect.gov/TA_WS/securities/auctioned?format=json
The rolling 250-record snapshot retrieved 2026-12-20 had SHA-256
e23a0af19db812d456b2b233f97b961622856579a73a997eadccb4617c476bb2.
Keep new Bill and Note issues (reopening=No) announced from 2026-05-01
and auctioned through 2026-12-17 in that snapshot. Take the first 15 per
securityType × (Allotted at High >= 50%) ordered by SHA-256 of UTF-8
"mmev-release-docs-v1/" + cusip. Eligible counts below/above or equal
were 24/21 for bills and 15/21 for notes. This is a snapshot sample of
one agency's reports, not the full period's auction population.

Columns below freeze treasuryAuctionResultsPressReleaseFileName, cusip,
securityType, the populated allottedAtHigh{Rate,Yield,DiscountMargin}Percentage
and SHA-256 of the original PDF. Each record also has an XML sibling on
TreasuryDirect (replace .pdf with .xml). The report itself is the only
model input. Group both questions together when estimating uncertainty.
"""

import hashlib
import re
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

import pypdfium2 as pdfium
from flagship_data import Item, binary, checked, choice

from mmev import media
from mmev.evaluation import labeled

BASE = "https://www.treasurydirect.gov/instit/annceresult/press/preanre/2026/"
RECORDS = """\
R_20260827_3.pdf 91282CRJ2 Note 97.63 aad8455c82bbbe18d9f0d9aba3ed4347a9ca76219f8cadc801773732c812afa1
R_20261116_2.pdf 912797XD4 Bill 7.39 54f99b8fde1883408a64d418176449cb009a1548b05295b58a00e58513c2043a
R_20261202_1.pdf 912797XQ5 Bill 35.43 0b5be5231037a94b5ece7cb1c0fb8a54199342088e7b423345beb0a719f24248
R_20260511_3.pdf 91282CQR5 Note 37.53 9b0d1baf86bd25d7ca0e08398eb3dab20e0f6c3028584415a3096cad4887c966
R_20260727_1.pdf 912797VU8 Bill 36.13 cf290a0667b24fbad7f2a4593a2d0f2454fcea85e5e6a18e2652b5d0e1efe0b1
R_20260810_1.pdf 912797WB9 Bill 96.11 4c98fd9db158e8cb8139a721aa25ab42431f0515be0dfd1acd06c3b8fc015ea1
R_20260512_3.pdf 91282CQQ7 Note 22.00 642b688d4ebc84f02406185141cf545a68e1984d6483890ccee7bb2b343ba0e6
R_20260819_1.pdf 912797WG8 Bill 25.88 e151ceef00816392a02c07c818d691c87f58253c620922884fda935e1365d8cc
R_20261123_1.pdf 912797XE2 Bill 53.42 06b81437dbc94ea7ca0ad734f3f849e9208911c30f4257ef7613d98d944ba5a5
R_20260727_3.pdf 91282CRA1 Note 51.71 b6f80ebb0c281e440a998961af48ee7f9f916c9709fdde57c26b11c594ac6cbb
R_20261118_1.pdf 912797XJ1 Bill 79.83 2206fd3c377406bf955b39eeadd5bb418d1dca2cabb67f701f99a112e48658df
R_20261029_3.pdf 91282CRV5 Note 63.94 4ec5fd0e4fb931faa78a1d35bac0d1e4e05c2be515885f75b491d33c21c4cb91
R_20261125_3.pdf 91282CSA0 Note 41.41 6f4dd4b033661e426b909d07a15a165942ce693155c9938a432227c8c2142141
R_20260812_2.pdf 91282CRF0 Note 65.27 a4b141227e6d3aa522ed708842c3d3f9668ad627eca6524a4af97af64ba30f9c
R_20260624_3.pdf 91282CQX2 Note 86.81 4c65455dc9af701046a5716a5d700c0b3224459c51bbae261881118eea286a46
R_20260729_1.pdf 91282CRD5 Note 81.82 11a6bc2dafda39baa6f35fa3c14ca10fc1c3cd20d9959d2b421c336cebdd73f6
R_20261102_2.pdf 912797WX1 Bill 49.23 f862fa89c943e1cd7de525940949646906d0df08ebeaea8ea3f93210f7550260
R_20261207_3.pdf 91282CSB8 Note 79.26 c9475755b84f525b7fdcd00447a323f7f3aa882d8ab40649589716df5ac0b313
R_20261112_3.pdf 912797XH5 Bill 53.24 d4e7f2a725cf32b11397d7c35726d16bf71218b2b592f035db83c86712255737
R_20261104_1.pdf 912797XG7 Bill 94.88 59575ce23ee0bacd7a6916bd9750696fea61c1193786fb35f93aeea165874a0e
R_20261214_2.pdf 912797XM4 Bill 76.63 486907c88eb26e2a23e11a04f18fde0d1c9f791a13c46f11c0b40eb636e29c39
R_20260727_2.pdf 91282CRB9 Note 69.04 73e997d6599690984b5e44b47bf3a704c1ed57159e3f841406b9d0b742deb66b
R_20260625_3.pdf 91282CQW4 Note 36.22 daf7d19a4055e00ad7d437325d9956cfc5b7c82aa536191071ac11c8093c3e70
R_20261005_2.pdf 912797WU7 Bill 40.62 46ec10b3770d0db0925b8e631a6943affdd7e7ef3842ef85093c307da92ea20c
R_20260803_1.pdf 912797VV6 Bill 65.40 418ab0df8f6b59d2e935d7f5b9bf5d030700c1c5604195034017cd29f5d4d427
R_20260929_2.pdf 912797WJ2 Bill 70.21 8a709648ff862cd9b13ff463aa5a41dc85e6ef555fa7eccbe7db20a82b709416
R_20260908_1.pdf 912797WK9 Bill 79.10 44340cf2a2ff2d98349c429e6a9b72f7f613c7a0d0e7a6700d8f3595dd502e19
R_20261028_2.pdf 912797XB8 Bill 35.48 eb23ac3405939c746917c5d5d297e3253ffd039cbee073da4f2e636e8b68ca5e
R_20260528_3.pdf 91282CQT1 Note 71.23 dbb1e2ca726c699e701ed7e669332bc656a6f18284bbdeaadcdaf4726924bb6e
R_20260923_3.pdf 91282CRN3 Note 30.34 c224e1d506eba6eb564b2e1c32a2d19218ddd38488c22a12539ff2b758a4cbb5
R_20260928_1.pdf 912797WM5 Bill 37.89 7d40c139e7be519d456fdeac147ca9d48820b8c96808a7b794f0f96c0080f769
R_20261022_4.pdf 91282CRR4 Note 68.33 32022630f4163a0c3007369032a3f1a8b3ed3f25ee0f4733896e239da57628a3
R_20261109_3.pdf 91282CRW3 Note 73.41 9e17cbd831ee346651e30622416dfe5d857e0f0bb4aaa0b9bce3651ce090f89f
R_20261027_1.pdf 912797WT0 Bill 65.33 b60a8c562c20ad940b1999acaf98f859126aa33d47640021c2c37d74a27adcdf
R_20260629_2.pdf 912797VJ3 Bill 96.12 584fc8cf8d2191ea3d27b5a1bc958644738fa867b016739bf8d5e33b33f5caf4
R_20261130_2.pdf 912797XF9 Bill 67.43 aa967242d04b7c9d815b233f0f68956246a870609ade39dde294c3b4aef5ddb0
R_20260804_2.pdf 912797VR5 Bill 12.98 828c822a92751b17a5e1e58663dac5468baddca484720d800342ac0949bba7f1
R_20261124_3.pdf 91282CRZ6 Note 63.47 eccae940940a364310099c61b906c7b22dc130ecfcd13a4cdfdb1097b1e8260b
R_20260908_3.pdf 91282CRL7 Note 29.35 932efcb42f4cbc49bb4f3f669b677bcfbc442a88820c7b4c28f0550002f802b3
R_20261216_1.pdf 912797XS1 Bill 34.79 a7a0b74551063b36ed85642f5bb044b3efd6a3d1d419f2643a87c5c1a3eb9ec8
R_20261026_2.pdf 912797WW3 Bill 61.74 0e53306e6085e5555b78a71acadd69216e4ac7bc16e1b3f5592f447a25b126e4
R_20260728_2.pdf 91282CRC7 Note 95.17 8b453f1ac8722d3b0aee4e6bd91c1121e9dcc48c9cf9b89fd58a6d4904a2a296
R_20260706_1.pdf 912797VS3 Bill 0.86 2aba6261d40fdf017acae91d6c10ca31fb2f5ebb5286f85825a9b11499333346
R_20260831_2.pdf 912797WD5 Bill 49.27 42b6c14df560d1a7bc29c9187aabc61dde876c079516906ce6b466df3c1ed802
R_20260930_1.pdf 912797WS2 Bill 59.30 8a235ab990a09e06d889c8dc547a49807346a0e2ccbe5b1a2ada4af6bb27f361
R_20260923_1.pdf 912797WR4 Bill 40.67 5a2aa45a36037f60698319c0a4c95d2b574f9bdc295751a09e70ce2e90de0ccd
R_20260527_3.pdf 91282CQU8 Note 75.22 edbddcc34db2ab3efd5ea4c2eb27158ccc206f07400c401e5d795441043329ab
R_20260824_2.pdf 912797WC7 Bill 59.64 27aa5ed1f530990a8ee8a2a5c2b07edc26ad42548c8985d80200e116ea925a86
R_20261125_4.pdf 912797XK8 Bill 34.91 381d18b6e1520413bf90508aa2ec2c215f12b4cea83c8b77dcc1c3973bad7565
R_20261209_1.pdf 912797XR3 Bill 29.08 1d34e565cc19c7bc408bf2380926937f04e70bef9e74c527bc685b1db51b1ba2
R_20261028_1.pdf 91282CRS2 Note 11.37 bd26c2be22bfabb6b9c72b1891bed3b9f3e0f484ad57770f19717b333028208b
R_20260924_3.pdf 91282CRM5 Note 91.11 7b56b32a70ddb81603323d3de0a6f97f4907ededa47fb2977f6d80efd146c2a9
R_20260922_2.pdf 91282CRP8 Note 33.42 fb518cecfdb20a5d8e1b6e4317088b9ffa831083a133db18e46a397e2f259e60
R_20260623_2.pdf 91282CQY0 Note 5.66 f69e2c8df3fe0c7611042e41205ad48313c42a51330e27e52f5e414b511a51c8
R_20260609_3.pdf 91282CQV6 Note 42.92 c1da68fa6ef847254efef46473ea8e3d54b9f93312670bf6de21e91f2865114a
R_20261006_2.pdf 91282CRQ6 Note 8.35 700a5b04f292c74592618cc32247e9512f49efb1cfc3ce5b1b6d7f4e3e642bdf
R_20260826_3.pdf 91282CRK9 Note 19.22 909ca7a539d22291783492ce3c562000b435d73c093ea88b7a3b7f20050d403d
R_20260707_3.pdf 91282CQZ7 Note 2.17 429b7e6d36a9b17e884313da4d6b30bd078ee8065893f896fa4561f835dbcd22
R_20260811_2.pdf 91282CRG8 Note 18.31 fbfea22320d858c8c266ebb534f0faf8598c9f09d2e95901c78e2bb544393ff2
R_20260526_4.pdf 91282CQS3 Note 42.14 8ea41db659fd55da33118430eae4b03b29a74ffc2bcf4a0f8cb9053d20c4568d
"""


def _fetch(path: Path, checksum: str):
    if not path.exists():
        with urlopen(BASE + path.name, timeout=30) as response:
            data = response.read(2_000_001)
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"Unexpected download for {path.name}")
        path.write_bytes(data)
    return checked(path, checksum)


def _verify(path: Path, cusip: str, kind: str, percentage: str):
    """Cross-check the frozen TreasuryDirect values against both published layouts."""
    with pdfium.PdfDocument(path) as document:
        info = document.get_metadata_dict()
        if len(document) != 1 or any(info[k] for k in ("Title", "Author", "Subject", "Keywords")):
            raise ValueError(f"Unexpected pages or document metadata in {path.name}")
        with closing(document[0]) as page, closing(page.get_textpage()) as text:
            body = " ".join(text.get_text_bounded().split())
    fields = (
        rf"CUSIP (?:Number )?{cusip}\b",
        r"Security Type "
        + kind
        + r"\b"
        + r"|Term and Type of Security \d+-(?:Day|Year) "
        + (r"(?:Note|FRN)" if kind == "Note" else "Bill")
        + r"\b",
        rf"Allotted at High {re.escape(percentage)}\b",
    )
    if not all(re.search(field, body) for field in fields):
        raise ValueError(f"PDF disagrees with TreasuryDirect labels for {cusip}")


def build(root: Path):
    folder = root / "release_docs"
    folder.mkdir(parents=True, exist_ok=True)
    for row in RECORDS.splitlines():
        name, cusip, kind, percentage, checksum = row.split()
        path = _fetch(folder / name, checksum)
        _verify(path, cusip, kind, percentage)
        questions = dict(
            classify=choice(
                "Which type of Treasury security was auctioned? Count floating-rate notes "
                "(FRNs) and 5-year inflation-protected notes as notes.",
                ("Bill", "Note"),
                kind,
            ),
            verify=binary(
                "Was the percentage reported as 'Allotted at High' at least 50%?",
                Decimal(percentage) >= 50,
            ),
        )
        example = labeled(dict(input=[media(path)], questions=questions))
        yield Item("audit", "real-pdf", f"treasury-{cusip}", example)
