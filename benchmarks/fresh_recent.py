"""iNaturalist Licensed Observation Images, accessed December 19, 2026.

Source and licensing: https://registry.opendata.aws/inaturalist-open-data/
Observation pages: https://www.inaturalist.org/observations/{observation_id}

Freeze the first 100 API results per iconic taxon sorted by ascending ID,
pooling the first 200 insects because page one had only seven observers.
In the LABELS order below, sort each pool by SHA-256 of the UTF-8 string
"mmev-recent-v1/{observation_id}". Keep the first ten species-rank research
observations per group with a distinct observer and species across the panel.
Require October 2026 observation and local upload dates, CC0 observation and
CC0 first photo on the iNaturalist Open Data bucket as a JPEG. Dates come from
contributors. Dates cannot prove absence from pretraining.
"""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from pathlib import Path
from urllib.request import urlopen

QUERY = (
    "https://api.inaturalist.org/v1/observations?quality_grade=research&photo_license=cc0"
    "&license=cc0&photos=true&d1=2026-10-01&d2=2026-10-31&order=asc&order_by=id"
    "&per_page=100&iconic_taxa={group}&page={page}"
)
LABELS = {
    "Aves": "bird",
    "Mammalia": "mammal",
    "Reptilia": "reptile",
    "Insecta": "insect",
    "Fungi": "fungus",
    "Plantae": "plant",
}

# Each line contains the observation ID, first photo ID, iconic taxon,
# October day observed, October day uploaded and SHA-256 of the medium JPEG.
PANEL = """\
404948406 743730412 Aves 01 01 bbca4f8e0a95b855ff3f97da434276fb56785bb547fbefe0342b59f45d8bb414
404968219 743770479 Aves 01 01 a9a433629097b02259fca4dd48f1480e1c226fdbde55ccc4be08e98bcf506089
404987513 743806805 Aves 01 01 9787ef7975c370f880a77d29eeb1a90351b1ec9630a568007303f5936ff3dcca
405025059 744093544 Aves 01 01 2131b28775403170b66913b69968debfa6cdb9259091eac62834f73908ee802b
405000991 743831585 Aves 01 01 6066893c60841b7d8a63a698e4f54e82ef0ee5b65bc43d17a6c4d2992ed25c96
404996157 743823458 Aves 01 01 c102360117454dabccd23ccda8338463c3aa1413b73f9d1e6b8922c8db720228
404905305 743647304 Aves 01 01 9b261e8d5d1dca2285fbb6ede23c33947e72c018397edbc3f0b803a7f74cdec9
404936929 743709274 Aves 01 01 5b7c99d7a755f509cf7483f4a6b5a4b0c26c480125651150e88e2af8fd95ca46
404992252 743815680 Aves 01 01 879ed1a3318ee2bb97f1d05c0b47f54d9d815cfa79fadadcfe7b97b0b8af08d4
405025362 743880454 Aves 01 01 a5b8c24b1e3ec54c78fd806ff516db845b78401a11d3194d3d2f16e7afb58f1e
405193532 744220670 Mammalia 02 02 5a40ee7d37d509ee1d6c876494524a6d67d8230cb6845577eada82407bd34694
405042657 743914142 Mammalia 01 01 67dbffeeed4aa6809ccfe569588c726be48bb72410c826928721d0cad1c92b18
405057489 743944015 Mammalia 01 01 884d114f5644b52263da28b3393f1cda9ddba004d7a28032bb1a1853814aa483
405260586 744350498 Mammalia 02 02 df22d30284574a379011a78c09b9198d27d52d87bcbb47de2cca67b14d0e874f
405464197 744762071 Mammalia 02 03 4c140eaf677cd446deaa8b38340d9f9cd7d1466a1782e92303be87b5853eb80b
405601764 745035081 Mammalia 03 03 5ba62c06e57e4e64b710b0fb278cabee91ea6f1ebc117c809ee3a3053c714590
405538256 744909541 Mammalia 03 03 d7d5026c15b93068ad4e1ea147ca4169691f95e00de3199df7873f2634ec3fcd
405795327 745425907 Mammalia 04 04 04ae73196c8e97ab69d0442cf0f5ead6facc347bcdd81a949f7d1fcae3fcf5b5
405347212 744533868 Mammalia 02 02 75557d480accfa7e8c4cf48fa7a6040415f3180764ae61df5ce52bdcbe894367
405024248 743878504 Mammalia 01 01 ccba3bd062bef77037dd021f69ddf35d282c75d9c2f524588b5ec6519d959650
405629705 745087855 Reptilia 03 03 4393b9acb10ce97272ca6201fbfb5993bf57f22433f493f4c320141642bc37c1
405742234 745323666 Reptilia 03 04 892061a498d0f7c1c7a05a77d063885119917bcd0e8e9da952c5cce0ce3ff882
404988412 743808913 Reptilia 01 01 4651efd8b4c8167942e252d04b4d76c7ddd00630dae135bea69857bb7e135cd9
405300622 744429425 Reptilia 02 03 9b1ac7327abdf33762b11ff1642b9fcbe6df31e21c7d2b97b4fb3f6aeee296ca
404990486 743812288 Reptilia 01 01 9366a2f6a7d994616a7ce4bdc0e7dd0af54fa236ccad3f409c9a2b60edcdef0b
405115329 744062648 Reptilia 01 01 0624d6c3a3fe526627ca8fb925fe8f5392fe77474b305a3eaf7481d22c1b6a5f
405753769 745345622 Reptilia 04 04 bd1f3bf5d12f89d04416dfcd0e9a929781af93efa015afe912b0137bc57b5a53
405496910 744826777 Reptilia 03 03 b0dc4ffff69c9ff807690fdf95c9e430dcf4e53b6387e6f85c7efede5a631bcf
405133097 744102126 Reptilia 02 02 ba697d91c13e384335cef9c128028bc8ffca45583abf71cc81bb894ef8021096
405680319 745199137 Reptilia 04 04 2073e8fa9e7c662d3dab5082f5bcc534814fc4cfda20ac87c3f9fee0975c8cd7
404934981 743706700 Insecta 01 01 1584519446df90afb45a38b5b6368d1a8836abd17c442a49776dc74f6b29bb1a
405002654 743834829 Insecta 01 01 dd5334944376174adead82299fd075adeed19096bff20330edf0edfca8263648
404956192 743748150 Insecta 01 01 bccfc293be798867c962a5c5d34c2b1b9f3b91c9a9c8b4f9a4cecace7d497bae
404984557 743801463 Insecta 01 01 ad180d6fd67594b0de08a66a3e5ee590c6bb8311d6e26e1a6082bc99b11ee3fe
404998494 743828303 Insecta 01 01 4e522875a8587122410077e25e7d865a2508991a4b57b9528ee0a549f44a2dd0
405013526 743856505 Insecta 01 01 bffc554a97cec8a9ddaa15aca23f427f65a5125ec8047f850ad2fdcea0993487
404994923 743822168 Insecta 01 01 be94565ed49c0555db63b55ea5cdd364c53269dc291ebe27fac61aeb85c2bb42
405017549 743865583 Insecta 01 01 135f65f997d9c5c71f3ec7beb6453e1eee76d4104271b472ce7f4a9f65f28b4a
404954701 743744881 Insecta 01 01 be5487799a295c2c9f2b45a612a29dcf6eba8fe0ac77d27e13cf0d45bbc6a10d
404925947 743690777 Insecta 01 01 11c2254d97a8365179d71ef74e37a9438c40d7c9b2685e6ac3f04b72e6eed9dc
405184002 744200348 Fungi 02 02 8a66dc7997d3efa8f608abc4794251f14a892e4e1f9a451591576d1cc8df6e0d
405199623 744232771 Fungi 02 02 5718c1c259dfbd65cd8952ed7e235228a2d3b6a2e821cc7338a50d25c2dbcc15
405045957 743919668 Fungi 01 01 ec7f88c75c392ca4b8dfba54d67b5ac7a4dfdd867feb6304e4b35cda704e47e3
405135684 744107239 Fungi 01 01 6461f5648cf60817f77afecf4c980a833f72e7150a2fdc92876a6c989d8b2e2a
405233222 744298200 Fungi 02 02 44432911f0379898ba30fffcaf72ec05f73b29625c1548d90997cc371068db9e
405187564 744207793 Fungi 02 02 228aebdc55e012ecba382481c0ff64dca01f22af9045a613568efcea10565e3a
405025219 743877747 Fungi 01 01 aa43cc5551f5cd91a1a1a5d2d40a8b1c1f8af0c6e0c46ca9f43bf7876aa75f33
405104716 744040745 Fungi 01 01 34aa06b704fbfa87e96ee2bf6e47a45e76a663a078980dc245b17d5403691bba
405192604 744218873 Fungi 02 02 6f8be98d5988df7a636479abc4fe6e7e53a43e140910a918461b88b2750281b8
405081550 743991007 Fungi 01 01 fe4e9b3cb8329acc9c007378dd6b0178e8013af044732ad11c93af2a5bd03f85
404944506 743724794 Plantae 01 01 adf4cce34786566f254c3114d859758079d1816379f624236a9d379885398662
404948801 743733213 Plantae 01 01 1a089a5151c5ffec3c2e00d3e07f9bfa4c288c920eca08d76bcbaac93eae1d96
404902489 743641354 Plantae 01 01 a4eda3fc7841783d2cd16aa23213e8e19f8216bc0ffbac97533b735de378d542
404913888 743665651 Plantae 01 01 ea86c102e377a737901b4bf7e0598b733d9f097e8ce328a10ba74e01ea683fee
404918091 743673333 Plantae 01 01 52c87a2c525c7777b2d17663724e41a3b207de954a0756aeb37201a03f1930d2
404939954 743716648 Plantae 01 01 d25b57c69370df2cad8c908e25b8e8ff6805d4cd627f6a9299c9d6b29c1921d2
404943575 743723172 Plantae 01 01 7af13f2c287796ab9e68f9afb968166e3b39bc09e11a17b4e41786499b9bc905
404888202 743612796 Plantae 01 01 1a1f1e9ed4f7a6d863e677e94a9e4a4f874e604a3b45ce7c8593c4c19b984795
404894542 743625749 Plantae 01 01 c320f8b4f04730f2fab895a67cb865e5ed97c762b60a9ab3e2641cfc590c1500
404825979 743485691 Plantae 01 01 89820a20be2b499edeb373a9a03bece20ed2c39642de02c2a2255e897d7397ca
"""


def _download(photo):
    url = f"https://inaturalist-open-data.s3.amazonaws.com/photos/{photo}/medium.jpg"
    for attempt in range(3):
        try:
            with urlopen(url, timeout=45) as source:
                return source.read(2_000_000)
        except (OSError, IncompleteRead):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def _row(cache, line):
    observation, photo, group, _, _, digest = line.split()
    path = cache / f"{photo}.jpg"
    data = path.read_bytes() if path.exists() else _download(photo)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected photo for observation {observation}")
    if not path.exists():
        path.write_bytes(data)
    return {
        "source": "inat-2026-10",
        "id": f"inat/{observation}",
        "files": [path.name],
        "questions": {
            "classify": {
                "type": "choice",
                "instructions": "Which group does the main organism in this photograph belong to?",
                "criteria": dict.fromkeys(LABELS.values()),
                "label": LABELS[group],
            }
        },
    }


def build(cache: Path) -> list[dict]:
    """Verify the frozen images against a static snapshot of the community labels."""
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda line: _row(cache, line), sorted(PANEL.splitlines())))
