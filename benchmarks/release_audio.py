"""90 new observer-disjoint wildlife recordings for the flagship audit.

Use the 2026-12-19 https://api.inaturalist.org/v1/docs/ observation snapshot
described in wildlife_holdout.py. On 2026-12-20, exclude all 372 earlier
recordings and observers. In order Insecta, Amphibia, Aves, take the first
30 remaining eligible observations per taxon by descending observation ID.
Require research grade, sound only, a credited CC BY first recording of at
most 12 MiB, and five full seconds of audio with at least one nonzero sample.

Each observation URL and recording credit appear below. The first five
seconds are converted to 16 kHz mono WAV with PyAV 19.1.0. The original
recording is https://static.inaturalist.org/sounds/{sound}. Observation dates
are self-reported. The label covers the whole observation and the first
five seconds can contain background calls. No audio is redistributed.
"""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

from mmev import media
from mmev.evaluation import labeled

if __package__:
    from . import wildlife_confirm, wildlife_holdout, wildlife_test
    from .flagship_data import Item, choice
    from .fresh_sounds import RECORDINGS, _clip, _download
else:
    import wildlife_confirm
    import wildlife_holdout
    import wildlife_test
    from flagship_data import Item, choice
    from fresh_sounds import RECORDINGS, _clip, _download

SOURCE = "wildlife-audit"
QUESTION = "Which animal group is making the main sound in this wildlife recording?"
SHA256 = "a4531fcddbfa03a79a4ae09f17f7b9fb22bc11b15d272cd412d1408cc7bd9ee2"


def _verify_split(panel):
    previous = wildlife_holdout._locked(wildlife_test)
    confirmation = wildlife_holdout._locked(wildlife_confirm)
    holdout = wildlife_holdout._locked(wildlife_holdout)
    wildlife_holdout._verify_split(holdout)
    if panel.keys() != RECORDINGS.keys() or any(len(rows) != 30 for rows in panel.values()):
        raise ValueError("Expected 30 wildlife audit recordings per class")

    recordings = [
        r
        for group in (previous["test"], confirmation, holdout, panel)
        for rows in group.values()
        for r in rows
    ]
    all_rows = previous["development"] + recordings
    for field in ("observation", "observer", "original", "pcm"):
        if len({r[field] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Repeated {field} across wildlife panels")
    sounds = [sound for group in RECORDINGS.values() for _, _, sound, _ in group]
    sounds.extend(r["sound"] for r in recordings)
    if len({sound.split(".")[0] for sound in sounds}) != len(all_rows):
        raise ValueError("Repeated sound ID across wildlife panels")

    for rows in panel.values():
        for row in rows:
            if not "2026-05-01" <= row["observed"] <= "2026-09-30":
                raise ValueError("Observation outside the audit period")
            if not "2026-05-01" <= row["created"] <= "2026-12-19":
                raise ValueError("Upload outside the audit period")
            if row["license"] != "cc-by" or not row["attribution"].strip():
                raise ValueError("Missing CC BY credit")
            if row["url"] != f"https://www.inaturalist.org/observations/{row['observation']}":
                raise ValueError("Mismatched source link")


def build(root: Path) -> Iterator[Item]:
    """Yield one file per observer in digest order, with the confirmation question."""
    raw = json.dumps(MANIFEST, sort_keys=True).encode()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Wildlife audit manifest changed")
    _verify_split(MANIFEST)
    cache = root / "release_audio"
    cache.mkdir(parents=True, exist_ok=True)
    rows = [(row["original"], label, row) for label, group in MANIFEST.items() for row in group]
    for digest, label, row in sorted(rows):
        path = cache / f"{digest}.wav"
        _clip(_download(cache, row["sound"], digest), path)
        if wildlife_test._wave_hash(path) != row["pcm"]:
            raise ValueError(f"Decoded waveform changed for observation {row['observation']}")
        questions = {"classify": choice(QUESTION, RECORDINGS, label)}
        example = labeled(dict(input=[media(path)], questions=questions))
        yield Item("audit", SOURCE, str(row["observation"]), example)


# SHA-256 of decimal observer ID, original sound file and raw 16-bit PCM samples.
# fmt: off
MANIFEST = {
    "Bird": [
        {
            "observation": 404395156,
            "observer": "05c87cd23a26b60e46e872a1832afa2fea2ee831937fcb687d05ec8c81228e61",
            "observed": "2026-09-28",
            "created": "2026-09-29",
            "url": "https://www.inaturalist.org/observations/404395156",
            "sound": "2177867.m4a?1790663944",
            "license": "cc-by",
            "attribution": "(c) Wendy Herniman, some rights reserved (CC BY)",
            "original": "38108f0e8ade747e95e9fc945ef501b2e3b197da5282afee315a54bc06079c9c",
            "pcm": "1340437ef8f5eeac0475870f07e08cb3d008611aa4a095f2fbcd811fcd1c1b0c"
        },
        {
            "observation": 404393127,
            "observer": "ed11c500a4aef1ba2e62d525ef393671e812ac2355fecdd86a962bd309418a0a",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404393127",
            "sound": "2177855.wav?1790662619",
            "license": "cc-by",
            "attribution": "(c) Evan Herman-Tran, some rights reserved (CC BY)",
            "original": "a768ec4a2c071895f7756ccd07099a28318c37d6051ab2caaadcf6308bbec9b8",
            "pcm": "29e6b55f0b36975a312876c44b305d51bac66abb6d29610000cdac7343a9a22c"
        },
        {
            "observation": 404338687,
            "observer": "27b385aaf0e92e54e30c9e479f8cc781334b8672586b863b0891735ef3b9103d",
            "observed": "2026-09-29",
            "created": "2026-09-29",
            "url": "https://www.inaturalist.org/observations/404338687",
            "sound": "2177580.m4a?1790642475",
            "license": "cc-by",
            "attribution": "(c) Ian Rainbow, some rights reserved (CC BY)",
            "original": "3367151b656eff5d4aad1954a6813ea6bf9567d9c9435f35682bc53a6c1e2494",
            "pcm": "499f9574ee78aa57074bca270d11e43d892504b68787ee6303b1e3182c3c131e"
        },
        {
            "observation": 404338385,
            "observer": "3d81f0d5917724203745113bc1ab7d62f953cbbc69ab9e95b1089c04f1d8857e",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404338385",
            "sound": "2177579.wav?1790642373",
            "license": "cc-by",
            "attribution": "(c) Charles Swift, some rights reserved (CC BY)",
            "original": "21616b06cec8be5e766df3e921e08baa0850e85f8bdb77c0c761fe186576c35d",
            "pcm": "ae0525b0058567aec3fae27952d69a727bc71f44f943523c1fc320e96e127966"
        },
        {
            "observation": 404327078,
            "observer": "eca6a6aa79dda5f6d6aec5a9e8dc967168bd88c4ab881d8d4f35e9a824acff61",
            "observed": "2026-09-29",
            "created": "2026-09-29",
            "url": "https://www.inaturalist.org/observations/404327078",
            "sound": "2177507.m4a?1790638640",
            "license": "cc-by",
            "attribution": "(c) TJ Jones, some rights reserved (CC BY)",
            "original": "d3ba8645e8a7acc5dedf4ecb9e5abac562631869feaa676b455a896a1840d775",
            "pcm": "3388f091e6824166ce6add4df33e150c3b5090530cc9c03be4b9d10f2e068c49"
        },
        {
            "observation": 404315064,
            "observer": "e853f0810deaf9eefb67fa29c74d1360d67019793f69258d27c5bf067518a30d",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404315064",
            "sound": "2177377.wav?1790634712",
            "license": "cc-by",
            "attribution": "(c) Sam Hambly, some rights reserved (CC BY)",
            "original": "71444b2e0fe17bbf999ad98e5fed4bd928daf279055ae75c4fd292e76b63ab02",
            "pcm": "414b4c823051dff217c39a75104c78aefa85a4e882af25edf709dc07e0387638"
        },
        {
            "observation": 404272812,
            "observer": "6887dbb271eacb48bd6881f43b2cb2688b2917f2c7728e4b5f6306bdd266b177",
            "observed": "2026-09-27",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404272812",
            "sound": "2177206.m4a?1790624494",
            "license": "cc-by",
            "attribution": "(c) Fiwi/Finn L., some rights reserved (CC BY)",
            "original": "82549bacad72496e22c67e52de4520387f3d9920e2f2ffcff2a4dac523fd250d",
            "pcm": "c8608414b66bcc903e8201f48d11365658fd776098698baf83451d63ec0c27a3"
        },
        {
            "observation": 404257396,
            "observer": "828dacf8a0d3bee284c65e943828487b123373c454677159ace9b7e24c374f97",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404257396",
            "sound": "2177122.m4a?1790620901",
            "license": "cc-by",
            "attribution": "(c) Alexander Hodgson, some rights reserved (CC BY)",
            "original": "3db601709f9611a9b02f268f721b54de9647a35ffbf56c8a4d96deeaef8611c1",
            "pcm": "c661ebbc34feab1b33ac75eccc6946dd4e7d910d965c3d0146296e9b509bd815"
        },
        {
            "observation": 404185459,
            "observer": "4dfa341e1d994bad816ea42d4ac8fb82b60c9f54e1af0a4863858efe270f0f47",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404185459",
            "sound": "2176693.wav?1790604211",
            "license": "cc-by",
            "attribution": "(c) Gazza, some rights reserved (CC BY)",
            "original": "e9576ad6454e6881027930c157b37a03dc1392f7d37ec546c14ff53b371dea0e",
            "pcm": "03dde3d950e9bb18a5cd8a313646ad6c8e9a01b67694e971731488740c014ae5"
        },
        {
            "observation": 404177831,
            "observer": "616d39ef93aaded4acee7bf0e83f30b2b824ef33a6153c21a9d7c2166691e91f",
            "observed": "2026-09-27",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404177831",
            "sound": "2176639.m4a?1790601255",
            "license": "cc-by",
            "attribution": "(c) Jessica Souza, some rights reserved (CC BY)",
            "original": "01d462ce396147fea2756d5b2cffe512a38b4f756c05b7af5a8ef80b289f6ab2",
            "pcm": "741fcac8dc5cdfbf7f76ba575f934668e7fad0876ea9d49fec03f60183ff55e7"
        },
        {
            "observation": 404173022,
            "observer": "3724aee261ca7fd5371140e8f3f371ec2bc28a4d9dc17f4742f01269a3c09cf1",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404173022",
            "sound": "2176617.wav?1790600000",
            "license": "cc-by",
            "attribution": "(c) ginko14, some rights reserved (CC BY)",
            "original": "3b4fbe0c8788880c3960134914f01a263c4a6621f7b29a4231b6a68cb897992e",
            "pcm": "228768225a8e0dc35a881cf558c7738233df4be7834ada55964248aaee8e7b64"
        },
        {
            "observation": 404163043,
            "observer": "1d2da1e7c1350f25de915e75d5efe8231554c2cc410f6e5212d2a3525a97b836",
            "observed": "2026-09-28",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404163043",
            "sound": "2176556.m4a?1790596675",
            "license": "cc-by",
            "attribution": "(c) porkytama, some rights reserved (CC BY)",
            "original": "3d3e813f2fab622eea312b66d51721cfa8c79dd1a22c571679da928300129e1f",
            "pcm": "56ec787b8debd49539507f60cc9ebbd5948401701bd22cb86c858448c5581acb"
        },
        {
            "observation": 404105815,
            "observer": "2c8c8993578d1ec0c5c38cff260ba7d7b317fde244623d10b180c2250b126e91",
            "observed": "2026-09-25",
            "created": "2026-09-28",
            "url": "https://www.inaturalist.org/observations/404105815",
            "sound": "2176205.wav?1790571224",
            "license": "cc-by",
            "attribution": "(c) lunarjade, some rights reserved (CC BY)",
            "original": "505ba593b027a0e8f900f6d44f7a466a6e92beaa88a3742e19222c52465abd17",
            "pcm": "dc356e6c95995a11d7e3e7bf16e8172d1200612f7dd8bcb5119f9468bae1c91f"
        },
        {
            "observation": 404062746,
            "observer": "5f6df7532d49def9d00bbd6b6148372a5390f716440a10e1db82dcfc2be7260c",
            "observed": "2026-09-26",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/404062746",
            "sound": "2175990.wav?1790558037",
            "license": "cc-by",
            "attribution": "(c) Tomás Carranza Perales, some rights reserved (CC BY)",
            "original": "b24449acf77ab3b42937262802c540e530c2dc65de694727768854a75599c80b",
            "pcm": "0c73f156bce49d145130856369aa66c61281d3d3762bff7e30fdb1a5087e4831"
        },
        {
            "observation": 404031219,
            "observer": "22f0cb2ad82e66feca3bf77775351ab9eb875cd591ada453e3de40ef4d3d6364",
            "observed": "2026-09-27",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/404031219",
            "sound": "2175790.m4a?1790549929",
            "license": "cc-by",
            "attribution": "(c) Elliot Greiner, some rights reserved (CC BY)",
            "original": "84b62daaf59811cfde15ca164d140725e7468504bd3affa819d67facb7515a2c",
            "pcm": "3ee909012ea93c50ff07351f4b222858b0c0ca8686e0637d2d94f1056ea404ca"
        },
        {
            "observation": 403982963,
            "observer": "a9399f7544271aabd81bcefa4ff951677685c70a27e165bfb67c0b8bd9c1b519",
            "observed": "2026-09-27",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403982963",
            "sound": "2175595.m4a?1790540069",
            "license": "cc-by",
            "attribution": "(c) northerly, some rights reserved (CC BY)",
            "original": "d721ffcc620b4ed4e6893098209b9ff0493ef49916c8987be80fe93baac8a70b",
            "pcm": "81e722f486cea578f915c852562894f332b8582eef16c19bff9e79f95eaa968f"
        },
        {
            "observation": 403953590,
            "observer": "59a73bdfcd9f345977b29d3b6c319096aad31cba69538a22014a474b68aeff41",
            "observed": "2026-09-27",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403953590",
            "sound": "2175508.m4a?1790534905",
            "license": "cc-by",
            "attribution": "(c) Jonathan Kade, some rights reserved (CC BY)",
            "original": "6adea79d0bb3ff44076e61239fbf6c781bb0cb34f491f41968cbf370b962498e",
            "pcm": "715226ae4a99ed299eb783519771bc228473e6da839f66348e56dceca473812b"
        },
        {
            "observation": 403952037,
            "observer": "8938c08e7b8d6b6695f9d410988716a2a2a52bfbac321f43fcc9076067f46471",
            "observed": "2026-09-24",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403952037",
            "sound": "2175503.m4a?1790534620",
            "license": "cc-by",
            "attribution": "(c) Valentin Moser, some rights reserved (CC BY)",
            "original": "b1a5fed967d6763f50d898fdd5b95076dc5bb5e6241b02bbf247afb9e7c1a361",
            "pcm": "150cb9360fe6616fd75f253d048223b04bdf525f5a6b6e3b410408a677a2e0f3"
        },
        {
            "observation": 403937430,
            "observer": "4ad9c7cf1fe159064ea3bbfa325bb1a707dd3b66e14d8c66ad60eeb0f33bcd93",
            "observed": "2026-09-27",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403937430",
            "sound": "2175456.wav?1790531840",
            "license": "cc-by",
            "attribution": "(c) S.R., some rights reserved (CC BY)",
            "original": "0cacd98eee004abd53b8b6a6b592bf93fae3332940a2cd8a61d0cdc294049161",
            "pcm": "40fe429c0f86687b4661e8b6185e77cdab3dc6ef3e39cf5a1a08f7c04f87074d"
        },
        {
            "observation": 403936712,
            "observer": "9dc350b84b3ab7468ac6aa304834b4166cb0514b6f06e959ae31c53cceb3acc3",
            "observed": "2026-09-27",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403936712",
            "sound": "2175455.m4a?1790531683",
            "license": "cc-by",
            "attribution": "(c) Corvi Zeman, some rights reserved (CC BY)",
            "original": "fd438cabfa20a595d038aa8938a80d62422b070e2b51b55505d24d02bcf700e2",
            "pcm": "df9e3ad5ac33ee8fdeeec505a1d1363365b370aaaa03a11f602b33b62b19e38e"
        },
        {
            "observation": 403925498,
            "observer": "36930176b7ba42514d7f7f70647f8c4a95a27cd8e20fd78dbd0e9ad81baeb7ad",
            "observed": "2026-09-26",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403925498",
            "sound": "2175419.wav?1790529382",
            "license": "cc-by",
            "attribution": "(c) Emerson, some rights reserved (CC BY)",
            "original": "add112e2cbfb1584a46278392dee2633c3b462631cad06ced93138f35adb2c5f",
            "pcm": "167d385c67c7aeb045b97e9e8ce903728675b026c1ecbf0d477ad2b4f6ca2ea7"
        },
        {
            "observation": 403725346,
            "observer": "fb291e4840e1959b865c042902a32b31fcb2a40b180ce50bf3a335eaa2744103",
            "observed": "2026-09-03",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403725346",
            "sound": "2174316.wav?1790470075",
            "license": "cc-by",
            "attribution": "(c) Thomas Jaeger, some rights reserved (CC BY)",
            "original": "4e4737d28ef8439d5b53259bf273aaf739cba86ca537a2a179e3cd7ed0984637",
            "pcm": "46ee908f38f83090f643f632c36da133d58ea43fa9ec93613ebc7c72e6e40306"
        },
        {
            "observation": 403707767,
            "observer": "74633e0071de98114daa5bddd040d3b3177b8ff03ea2b0a0d9c74056d61a81e2",
            "observed": "2026-09-25",
            "created": "2026-09-27",
            "url": "https://www.inaturalist.org/observations/403707767",
            "sound": "2174222.wav?1790465062",
            "license": "cc-by",
            "attribution": "(c) Sabarni Sarker, some rights reserved (CC BY)",
            "original": "0cbb6dd6e36e3e35b2dcdc8c49b29a60e6ab983c056b4883877867f9420bfe71",
            "pcm": "abc898a7c8238fc82eda6f9b0d311ec95f65ef5f7dfadb3709296319ff908714"
        },
        {
            "observation": 403656323,
            "observer": "da17b68977174ca6ef8c34a175134e4b47c807c9d73414579837026fcb3211da",
            "observed": "2026-09-26",
            "created": "2026-09-26",
            "url": "https://www.inaturalist.org/observations/403656323",
            "sound": "2173854.mp3?1790453418",
            "license": "cc-by",
            "attribution": "(c) Nikki H, some rights reserved (CC BY)",
            "original": "c8f67424f2809064fe94ccb025f3e126ad8f4ce49f8a39d969718525744e064b",
            "pcm": "451a70399115272cabfc29f739e0945786fbddc940a4989310291792290463ca"
        },
        {
            "observation": 403599188,
            "observer": "b1a05b446daee197de9cb238cab0669ed7eda2685119034fe0571135968b1afe",
            "observed": "2026-09-26",
            "created": "2026-09-26",
            "url": "https://www.inaturalist.org/observations/403599188",
            "sound": "2173556.mp3?1790441861",
            "license": "cc-by",
            "attribution": "(c) nerpanura, some rights reserved (CC BY)",
            "original": "533a29def76390d5f740a32b7e50ae2f55f89acce7757791c69eed57d93b78d2",
            "pcm": "4bd5c110c76208510cb99c1f1fc5f8a544d27c8c15cd9c9c7c6f568c19aae3f3"
        },
        {
            "observation": 403597474,
            "observer": "f452aba25be5795c4e13ba58ab4d8eb7598a562cadbb22a036cd6dd632c6f543",
            "observed": "2026-09-26",
            "created": "2026-09-26",
            "url": "https://www.inaturalist.org/observations/403597474",
            "sound": "2173545.m4a?1790441609",
            "license": "cc-by",
            "attribution": "(c) Nicolás Baresch Uribe, some rights reserved (CC BY)",
            "original": "952b3f529229f5f1f48668c22e09dc8f607090256045cbc5c72e59685b2957f6",
            "pcm": "ecd94b969df8708210e46c9a643a4d32c9274341d9c927447321d6ae0372bed1"
        },
        {
            "observation": 403410903,
            "observer": "0aaef30b56e243a166431523e0a84e2e6f2517ba4314d0205ef0aba4c6e273dc",
            "observed": "2026-09-25",
            "created": "2026-09-25",
            "url": "https://www.inaturalist.org/observations/403410903",
            "sound": "2172585.m4a?1790381290",
            "license": "cc-by",
            "attribution": "(c) Chet Burrier, some rights reserved (CC BY)",
            "original": "82647630bf2aad8d442e87f587980c8a550a0a5f11dcf10d0d402289ce5a747d",
            "pcm": "e0a6acf22a4ae2f044e2b4b06f5501ad4b34b3fefba7cca62ad0de37bc5a0e32"
        },
        {
            "observation": 403389611,
            "observer": "5ca72609f0e653c1ff39c2e69ee8759b72181326929d1172f28858cd3a380a9c",
            "observed": "2026-09-25",
            "created": "2026-09-25",
            "url": "https://www.inaturalist.org/observations/403389611",
            "sound": "2172498.m4a?1790374825",
            "license": "cc-by",
            "attribution": "(c) Kesava Garimella, some rights reserved (CC BY)",
            "original": "762162abe34251015867409c7c06cce803c9f8e9724514640ac6bd006bcf164d",
            "pcm": "83cf0a7074849e849e0b6591885ac7363df429b05a92c33f496d20c465f77293"
        },
        {
            "observation": 403361349,
            "observer": "2fce30116729cfc344d0350121998dc376a52430807ab54501d588f578c586ca",
            "observed": "2026-09-25",
            "created": "2026-09-25",
            "url": "https://www.inaturalist.org/observations/403361349",
            "sound": "2172377.m4a?1790367278",
            "license": "cc-by",
            "attribution": "(c) Helio Lourencini, some rights reserved (CC BY)",
            "original": "e05815434af5726e2e0ea4813e4343d3dac3cc90bd6a7a332f66c478cc34e03b",
            "pcm": "89740eeefd7137caf28c14e97c5ba0afe42f9efc8cc7f4e0d8e0bfe3111c1560"
        },
        {
            "observation": 403301446,
            "observer": "c1fbd5dd46645c2fd689191e1bd14ddd02357a464176a6eeb7ade263a43ecc10",
            "observed": "2026-09-25",
            "created": "2026-09-25",
            "url": "https://www.inaturalist.org/observations/403301446",
            "sound": "2172131.m4a?1790352298",
            "license": "cc-by",
            "attribution": "(c) Jamie VanBuskirk, some rights reserved (CC BY)",
            "original": "de402e2c432589ee2c126b39ba7cdbe4be17e40b02fbf69a683056c44de12a5b",
            "pcm": "6714958b4ca6dc1e010ad9718918c689e61931c85c63973c83b837a3506be0e2"
        }
    ],
    "Amphibian": [
        {
            "observation": 380628391,
            "observer": "7e0ec6b90ec7c4a484976d099a05095a697a29f29eabccdeed2071f2e839499a",
            "observed": "2026-07-12",
            "created": "2026-07-12",
            "url": "https://www.inaturalist.org/observations/380628391",
            "sound": "2068602.m4a?1783855245",
            "license": "cc-by",
            "attribution": "(c) Lisa Wiencek Gerbec, some rights reserved (CC BY)",
            "original": "95e2d0e1d82ab0303b398b69618141bdfc23aa3ae45f9826643b7c6507123d06",
            "pcm": "cf59c34b4e85792e7c29a737f2b4e2934f996e4cdcedf2f2912754eae58641c4"
        },
        {
            "observation": 379974692,
            "observer": "70fc39897b655c3b8498718cc1c9eca160d6db3999124e33c24122a18d10047c",
            "observed": "2026-07-10",
            "created": "2026-07-10",
            "url": "https://www.inaturalist.org/observations/379974692",
            "sound": "2065326.m4a?1783686543",
            "license": "cc-by",
            "attribution": "(c) Reanne (\"Bean\") Dunn, some rights reserved (CC BY)",
            "original": "0a9c27964b4c5fb66158abc155bf4f8e42d2b4c3abf933f8cf4fb0403a9d9700",
            "pcm": "50b93d6b463421df9c0f3b4ad2b51996ccd6380bbd6206fe3f12f1c0ebd40ada"
        },
        {
            "observation": 379511865,
            "observer": "1fbf70c1bdb339e6ae6128f576aff0fc9dc82a76d1e583b1681cd74c6a575966",
            "observed": "2026-07-08",
            "created": "2026-07-09",
            "url": "https://www.inaturalist.org/observations/379511865",
            "sound": "2063100.mp3?1783548253",
            "license": "cc-by",
            "attribution": "(c) Tim Johnson, some rights reserved (CC BY)",
            "original": "fef0fae85a8cb5f6ecaa1e67756a63a39a36136edadfb56a4d3093aa68f5382d",
            "pcm": "dec389be72d7ff80a18651e8a9c4e8d962f9e508a77d8094b2130cf2607fbe90"
        },
        {
            "observation": 379461832,
            "observer": "7957d33bb7f029bc8712ad0b50d95d8f8816f0d13faee753736243b7e5a0e1ab",
            "observed": "2026-05-21",
            "created": "2026-07-08",
            "url": "https://www.inaturalist.org/observations/379461832",
            "sound": "2062905.wav?1783537660",
            "license": "cc-by",
            "attribution": "(c) Gordon C. Snelling, some rights reserved (CC BY)",
            "original": "3b8c786af26394bb44be3e1e5b756771abee7e616332e948eb0cb0b00808bb76",
            "pcm": "bbf4f16f64e19617693fbcce08aee13e91857518ec5022889507aa371f66314a"
        },
        {
            "observation": 379275906,
            "observer": "d98b36f461a8344701eb620bdb74d84868c9c7bef30500f4ccac7d68ec08dcd4",
            "observed": "2026-07-07",
            "created": "2026-07-07",
            "url": "https://www.inaturalist.org/observations/379275906",
            "sound": "2062032.wav?1783482102",
            "license": "cc-by",
            "attribution": "(c) sofi v, some rights reserved (CC BY)",
            "original": "1f2196b184edc61da4b11d4849808d82276288e4b3a8f85dbc6cd27a8666b3ef",
            "pcm": "21d9bda0ffd4369cc0412456be6cceddc9562953bc7812c1bf545789b2364f84"
        },
        {
            "observation": 378848494,
            "observer": "506c5c2c014feecfa6e9d4d33e219e08e5314465358eb5c6f09975282e86c738",
            "observed": "2026-07-06",
            "created": "2026-07-06",
            "url": "https://www.inaturalist.org/observations/378848494",
            "sound": "2060015.wav?1783365172",
            "license": "cc-by",
            "attribution": "(c) John Keisers, some rights reserved (CC BY)",
            "original": "d9b79faf3300757e6aec0da9e6560bb0df82959ca6cfb47eb6ab12fea3569e6f",
            "pcm": "84fbb3efdf89ce5c79722cb43e416f474a6c0faaf46258f0b0da80e8249895a7"
        },
        {
            "observation": 378639010,
            "observer": "47397b13fe52b6526a82a2d47048011f07c39641ad980034b3c29ae7c5aaa186",
            "observed": "2026-07-05",
            "created": "2026-07-05",
            "url": "https://www.inaturalist.org/observations/378639010",
            "sound": "2059065.m4a?1783307321",
            "license": "cc-by",
            "attribution": "(c) Robert Stegmann, some rights reserved (CC BY)",
            "original": "3db533c0128cebbfd5c467d723036d3c4a4bec46ce174a549d7faf65b7b0b432",
            "pcm": "0092aba42c7cae11aa3b8d026ffe54f5aa639f78e83bdc6aba5e2839d15e8968"
        },
        {
            "observation": 378627292,
            "observer": "bca74ba38a1cf23b3bfa474cab79c1ee09ff48829925ee3ec7f6bbf32c3a7df2",
            "observed": "2026-07-05",
            "created": "2026-07-05",
            "url": "https://www.inaturalist.org/observations/378627292",
            "sound": "2059021.m4a?1783304304",
            "license": "cc-by",
            "attribution": "(c) Audrey Witherington, some rights reserved (CC BY)",
            "original": "ca25421896a32910df8cf2a8c5bb03154b046009b6658301908f9743fc838894",
            "pcm": "2be2c597d2550fb6942fc68ae7956279e1b73c5d8fafeb5d38f21a046741a249"
        },
        {
            "observation": 378308381,
            "observer": "ceb3e41773bf0783e585a6bb494a70fb250c0b267c6be71dffc247553dbd1fff",
            "observed": "2026-06-27",
            "created": "2026-07-05",
            "url": "https://www.inaturalist.org/observations/378308381",
            "sound": "2057559.m4a?1783234670",
            "license": "cc-by",
            "attribution": "(c) Алена Ручка, some rights reserved (CC BY)",
            "original": "e660fe248c9f62bd51d4d1cb818c907e2ffbe70e6e060f89b40c9c62d89c8909",
            "pcm": "8df518ac74fbc040227ed017af92a60d0820fcf684659931fc601a8795ff2575"
        },
        {
            "observation": 377928763,
            "observer": "8a3452784b7d770b816f2d809a0167dece7fdb53e230616323a007379fc674be",
            "observed": "2026-07-04",
            "created": "2026-07-04",
            "url": "https://www.inaturalist.org/observations/377928763",
            "sound": "2055607.m4a?1783134256",
            "license": "cc-by",
            "attribution": "(c) alicia penney, some rights reserved (CC BY)",
            "original": "167644e0d595c2ed673ca9ba51ec9e6783032e0464bc3dd85a125c4a027f11fe",
            "pcm": "b87706242ebcabec1bd7125944fd823bcc76a18fbf424d0c967e18f24ca65437"
        },
        {
            "observation": 377878103,
            "observer": "d5f39908fcb44c4f91b8d657bc4a44e4be8d911f7963bf89d244e550cfae08ad",
            "observed": "2026-07-03",
            "created": "2026-07-03",
            "url": "https://www.inaturalist.org/observations/377878103",
            "sound": "2055390.m4a?1783119155",
            "license": "cc-by",
            "attribution": "(c) Andrew Conboy, some rights reserved (CC BY)",
            "original": "647befca65ac9f05868f217f83cdfd2baf3092b5c6bccd54be6c73caf13e318c",
            "pcm": "cfceb1d598732c05350ba3cd19f1b092b08abc6510571c646d4b8585c75315b7"
        },
        {
            "observation": 376109123,
            "observer": "c0e96c4c241cd5e4ccbdb729db0616c6d1f8d7b5af5c8f97c4b6bf139e0b2898",
            "observed": "2026-06-28",
            "created": "2026-06-28",
            "url": "https://www.inaturalist.org/observations/376109123",
            "sound": "2046842.m4a?1782639335",
            "license": "cc-by",
            "attribution": "(c) David Gobbett, some rights reserved (CC BY)",
            "original": "9b19a54296b27fe093caa28d74fe522b0bafaca0f9d28c4fc5c1df0984c05564",
            "pcm": "43c662e7b588f98acd607d93fa29048246388b30b760edad38b0044b71e7ec88"
        },
        {
            "observation": 376060661,
            "observer": "710729cb3342119ef290d5dc57bc8dd952dee465e9e9f9797151a60f11cb19e1",
            "observed": "2026-06-27",
            "created": "2026-06-27",
            "url": "https://www.inaturalist.org/observations/376060661",
            "sound": "2046490.m4a?1782615816",
            "license": "cc-by",
            "attribution": "(c) danikraemer, some rights reserved (CC BY)",
            "original": "3c7358bcc4ace352bf11f9bc8821e7feb062c0e04df606a748118ab9c3a9cec1",
            "pcm": "91bae14b36f3914806150a0ae867b227bf260b000854b2e42711cc7e4c6d8e32"
        },
        {
            "observation": 375946117,
            "observer": "90f889e09b9a4be3cac0074eebb0d222b6a8a168b59c4f6b20c553d2ce933462",
            "observed": "2026-06-15",
            "created": "2026-06-27",
            "url": "https://www.inaturalist.org/observations/375946117",
            "sound": "2045839.m4a?1782590156",
            "license": "cc-by",
            "attribution": "(c) DDutrey, some rights reserved (CC BY)",
            "original": "9888bc90e6127ff1f2a0a14216e114a817dfcefbb9411d830ea3c83ebd7ef7b5",
            "pcm": "eb0e1bb2489f7c3285bd1a98d6a677501d56919a27be37a342d0cabfbd6b7a39"
        },
        {
            "observation": 375691907,
            "observer": "468c04159f243fa66a13b9fa18429e8ba85b30824b3fda61a2039d7b781d940c",
            "observed": "2026-06-26",
            "created": "2026-06-26",
            "url": "https://www.inaturalist.org/observations/375691907",
            "sound": "2044553.m4a?1782523222",
            "license": "cc-by",
            "attribution": "(c) lchaney, some rights reserved (CC BY)",
            "original": "70a0810e7283d0ea4aae3fc9254aa6516e598a6c206b9ecca11389277af792fb",
            "pcm": "65b34b5c1fc5c573e0f7e6b7282a66b4302cd8de871fcb4597de44b6a184c43c"
        },
        {
            "observation": 375404711,
            "observer": "7d180e41702c62db0968b2f972d3c747a73380c195846b1e0c620588d7fe4a60",
            "observed": "2026-06-25",
            "created": "2026-06-25",
            "url": "https://www.inaturalist.org/observations/375404711",
            "sound": "2043192.m4a?1782439128",
            "license": "cc-by",
            "attribution": "(c) Cody Stricker, some rights reserved (CC BY)",
            "original": "bb99cf2ef6e64a37492ad2b79515ccaafa76d0b842ebb30e08be7e5c1f65364f",
            "pcm": "e6f28cc8df210fb24b814269223ca3e8d557adefeff4a7219abeb58358acd293"
        },
        {
            "observation": 374851008,
            "observer": "997e167ebafd6d30b69d49de5d2b5d11fce8bac6bf121a407da7d780c7e90404",
            "observed": "2026-06-16",
            "created": "2026-06-24",
            "url": "https://www.inaturalist.org/observations/374851008",
            "sound": "2040322.m4a?1782290331",
            "license": "cc-by",
            "attribution": "(c) Maxim Shashkov, some rights reserved (CC BY)",
            "original": "3990984e29c240507648f32aa267851844c47a200d0395a78fcb69a0a24d0134",
            "pcm": "4c300c22ea769b2b7f9861440973ab75ab912da3a1f24eb88f8f9460a2e056bd"
        },
        {
            "observation": 374129211,
            "observer": "b60f249efcfc191fdd601e1b4d99e333d537aed160b1fdce596878df871e3e78",
            "observed": "2026-06-21",
            "created": "2026-06-21",
            "url": "https://www.inaturalist.org/observations/374129211",
            "sound": "2035730.wav?1782086142",
            "license": "cc-by",
            "attribution": "(c) Bob Nieman, some rights reserved (CC BY)",
            "original": "64f6ad6e89e651ad9b9e745871d57774ea4add0595eb5d6f6cd66dd2472c71f4",
            "pcm": "449dc067e15bb2bdf73d5ef470fff18fd5144ee2c65b2535c421d9c0bacd0b98"
        },
        {
            "observation": 374050144,
            "observer": "9673542116d6aa376e3591458611ecd61ec8cc07e2701dc20d01b345442a22bb",
            "observed": "2026-06-20",
            "created": "2026-06-21",
            "url": "https://www.inaturalist.org/observations/374050144",
            "sound": "2035397.m4a?1782071120",
            "license": "cc-by",
            "attribution": "(c) Brian Gratwicke, some rights reserved (CC BY)",
            "original": "3ab11374296e0c4b13052cd457fe3791b2fd9377ea286483523cefdaf0764d8c",
            "pcm": "c4bfd4197aa411b186033e90fb13800920e08ab02dcade96f7f1a41922ebd9bb"
        },
        {
            "observation": 373726861,
            "observer": "63ac8e3e1929f65d4fb6f3f6708bc9849edb524d073ae6b44e4c4dd8b2fc2c9a",
            "observed": "2026-06-04",
            "created": "2026-06-20",
            "url": "https://www.inaturalist.org/observations/373726861",
            "sound": "2033424.m4a?1781993938",
            "license": "cc-by",
            "attribution": "(c) Marcello Mastroianni Albuquerque Araújo, some rights reserved (CC BY)",
            "original": "af307ee94c726888344ec86ac3103ec548a6375eaa3b1da31818e5d4c0b71a6b",
            "pcm": "a2e7a00da9ac689d7f607a12a1fd06551b01618cda71cb6f07cb578a31571045"
        },
        {
            "observation": 373600988,
            "observer": "47768eb5115749f5173eb0081c52654c7398f0b2711f9459ed77db2bc6cc415b",
            "observed": "2026-06-20",
            "created": "2026-06-20",
            "url": "https://www.inaturalist.org/observations/373600988",
            "sound": "2032848.m4a?1781971371",
            "license": "cc-by",
            "attribution": "(c) Bryant Brumbill-Corral, some rights reserved (CC BY)",
            "original": "a0a5a305f46985df7db2424f0bb49af343725dd0affc4b54f758cefcba7894c6",
            "pcm": "7ebcf5df8541d5300c9ee9cc4327f89ae8295bf8c06427f17fdca5890615d43e"
        },
        {
            "observation": 373597455,
            "observer": "bef99a9c5c8589e84ec9f157695d20ea7a25bd3f44a50abfd0909e2479e07049",
            "observed": "2026-06-18",
            "created": "2026-06-20",
            "url": "https://www.inaturalist.org/observations/373597455",
            "sound": "2032827.m4a?1781970756",
            "license": "cc-by",
            "attribution": "(c) Evan H, some rights reserved (CC BY)",
            "original": "f61cd4b0f243d7b397e4131328e3e9d8d615273d74f459d408721edbfef9d083",
            "pcm": "11a603846314234eedb2583b009d5a02892eacbfabb4c71c714810bdbb01444a"
        },
        {
            "observation": 373542490,
            "observer": "5256baf61d245bb9445d3786ffc7b187065d8d0ca3497c5c06defbb4a1d2e09d",
            "observed": "2026-06-18",
            "created": "2026-06-20",
            "url": "https://www.inaturalist.org/observations/373542490",
            "sound": "2032572.m4a?1781959973",
            "license": "cc-by",
            "attribution": "(c) RL7836, some rights reserved (CC BY)",
            "original": "58004cadfabba8203e00b7a3d591bb82d79d72d0d5c9dad93bd100f9a5af5537",
            "pcm": "97d0eae09187fb85fafe172d9a9cd0956c8af6c47d44e114527a0b8099be9a0d"
        },
        {
            "observation": 373470377,
            "observer": "aa81be6fc2ea85ac9314146d6bc9e8f75119d2e5d416084fb365a8c49c0ba2fe",
            "observed": "2026-06-19",
            "created": "2026-06-19",
            "url": "https://www.inaturalist.org/observations/373470377",
            "sound": "2032146.m4a?1781935827",
            "license": "cc-by",
            "attribution": "(c) eklemp, some rights reserved (CC BY)",
            "original": "7dedb3eff5f1ca3b6951b8c69e743455d9d7008ebccbecc5932260637c2a7d31",
            "pcm": "9bbda07d146422f32b41ce3023bfe169e115be1026a8a4af450f024f0973f888"
        },
        {
            "observation": 373407584,
            "observer": "3f3452df80546148148a44bad04abcadb0c7abfbf4d90d66f436e2ff18b1a406",
            "observed": "2026-06-19",
            "created": "2026-06-19",
            "url": "https://www.inaturalist.org/observations/373407584",
            "sound": "2031810.m4a?1781915845",
            "license": "cc-by",
            "attribution": "(c) Steven Lamonde, some rights reserved (CC BY)",
            "original": "861579382bde664d6db3532ed4b953bc92f4ccb90d9d82ad527beca9bdc4c77e",
            "pcm": "10b3b9459d1b92cded2d6b256bd578d1f62595295e13c809a89a3c589bd04b8e"
        },
        {
            "observation": 372906199,
            "observer": "33c803cff6855c621311f47844c86cd7064a4e3fe8449274a6ffce97abb71548",
            "observed": "2026-06-18",
            "created": "2026-06-18",
            "url": "https://www.inaturalist.org/observations/372906199",
            "sound": "2028754.m4a?1781784551",
            "license": "cc-by",
            "attribution": "(c) 呂一起(Lyu yi-chi), some rights reserved (CC BY)",
            "original": "c311c4774673c989284bdd9a1012cc230fe8e67fb7b78f88ff5e677a8d6a5ac8",
            "pcm": "5f84fb7d0932777b2083df93fa49b3d76c9d45376436ef2bdd3933708d08834b"
        },
        {
            "observation": 372038400,
            "observer": "dd4f1a69805b1a27cc8d29f3fa155b0fcc7c0fd57ddf7dafc46eb6fcbf4ee116",
            "observed": "2026-06-15",
            "created": "2026-06-16",
            "url": "https://www.inaturalist.org/observations/372038400",
            "sound": "2023867.wav?1781548305",
            "license": "cc-by",
            "attribution": "(c) MIMI, some rights reserved (CC BY)",
            "original": "849b8a433998aa20c0872f5a5c9506dde3ba98fc1d093e1347ca85f69309648c",
            "pcm": "aad3d38b7b9dca28eec5c909621476349c93c68d03c838787ebd65579fa80d00"
        },
        {
            "observation": 371799720,
            "observer": "2578313c3478fdb321cf7a5b7bd1d31e13206e0a83dd0a052957b9b7d0e1d9c7",
            "observed": "2026-06-14",
            "created": "2026-06-14",
            "url": "https://www.inaturalist.org/observations/371799720",
            "sound": "2022527.m4a?1781480723",
            "license": "cc-by",
            "attribution": "(c) allan5519, some rights reserved (CC BY)",
            "original": "d725e0dc30c2424896ee869d3227d74c0e15a2b3b629cdf7c68a8f48821bab6b",
            "pcm": "8d8a87dc7cb9f5b6a95f3fb1984d38e27efc5a1935f0459e7f28c92902bbf243"
        },
        {
            "observation": 371519644,
            "observer": "cdc7ac5445dee7e25886cccc4f8c260c6da4dce38af5de0f062a3d70109c3345",
            "observed": "2026-06-14",
            "created": "2026-06-14",
            "url": "https://www.inaturalist.org/observations/371519644",
            "sound": "2020991.m4a?1781424865",
            "license": "cc-by",
            "attribution": "(c) pigeonquestions, some rights reserved (CC BY)",
            "original": "70f552b6b0827c792c17deef15e1c29fe331c2d208ab75ebc01baf2e2f1717fc",
            "pcm": "931b817150527251e6e70866b01972e693676842dba4dc6ff666e21458f3b47b"
        },
        {
            "observation": 371228676,
            "observer": "2239f64b7b5e26859f991ec7da45f83ba680bd678baf70440b522ef2f95828e4",
            "observed": "2026-06-13",
            "created": "2026-06-13",
            "url": "https://www.inaturalist.org/observations/371228676",
            "sound": "2019298.m4a?1781360138",
            "license": "cc-by",
            "attribution": "(c) gerardbertrand, some rights reserved (CC BY)",
            "original": "712bfcd3de2005d6249ec32b8cfaa1b5fb8a8bd6978909c3b046b15437537369",
            "pcm": "0ef892be410499ba827bb51759af5bc399d5954cbc35feeb442e22256de9989d"
        }
    ],
    "Insect": [
        {
            "observation": 392742974,
            "observer": "2e97d92a1f11f56aee3f44a59816237aab902ceba80435741c659f594eedad82",
            "observed": "2026-08-19",
            "created": "2026-08-19",
            "url": "https://www.inaturalist.org/observations/392742974",
            "sound": "2126005.m4a?1787169465",
            "license": "cc-by",
            "attribution": "(c) Marc-Olivier Beausoleil, some rights reserved (CC BY)",
            "original": "c2877f99873af52d8d7c77c59eaeb6f3a8ae9e0361705bb96ee974044a053cc6",
            "pcm": "4fc11ce38e581dc28265c505c71bdf8b782b3837d5060205287550cae5ed2f16"
        },
        {
            "observation": 392616399,
            "observer": "c35ab12b2209322f049ff7826a998ba1bc7c0a72bd276ad1268950a783b72cd9",
            "observed": "2026-08-19",
            "created": "2026-08-19",
            "url": "https://www.inaturalist.org/observations/392616399",
            "sound": "2125409.wav?1787135144",
            "license": "cc-by",
            "attribution": "(c) Clément Maouche, some rights reserved (CC BY)",
            "original": "c7f9539896d814e8ad7969b8b8ed963dbae465c7e6f903e9a64daf5051fc0983",
            "pcm": "708adf3fff808d8fa94447b4b6bdb15e12f68a054aec2aeedf8bfb9c4fccf2ac"
        },
        {
            "observation": 392541922,
            "observer": "2668ce21ccb36a67a29bd1544a482350508c8e0f4a00a755cdf02dace6ab5a8d",
            "observed": "2026-08-18",
            "created": "2026-08-18",
            "url": "https://www.inaturalist.org/observations/392541922",
            "sound": "2125082.m4a?1787103164",
            "license": "cc-by",
            "attribution": "(c) Megan Greenwood, some rights reserved (CC BY)",
            "original": "fe06fa4165532e5549de21446a234c680d4c670a595bfb9b1f76b24d79f4ba64",
            "pcm": "887f66620f0831f9bc066fafa763baf1b27099a5b76f4c7331aff2f81da4db96"
        },
        {
            "observation": 392437197,
            "observer": "ada22093a5cc655b5773c37a0dd29a89b3410b6a3371fbcb28f65a7aff4679b1",
            "observed": "2026-08-18",
            "created": "2026-08-18",
            "url": "https://www.inaturalist.org/observations/392437197",
            "sound": "2124525.m4a?1787076016",
            "license": "cc-by",
            "attribution": "(c) Henry Stiles, some rights reserved (CC BY)",
            "original": "24d1eb2cebee2190da90f74e122313415897a536448728f6d4df89642dffcdb0",
            "pcm": "02d915cf11402e4bca5099e34248cd29054002151bd2146a18b711c1703b7077"
        },
        {
            "observation": 392434472,
            "observer": "8f22c5a51b86353fd53d163c0bab4b75e85bf3e2e3c66b210ce0b858c6f00c44",
            "observed": "2026-08-18",
            "created": "2026-08-18",
            "url": "https://www.inaturalist.org/observations/392434472",
            "sound": "2124508.m4a?1787075317",
            "license": "cc-by",
            "attribution": "(c) Kurt R. Schwarz, some rights reserved (CC BY)",
            "original": "14975537efd117ed66d593d923ba02fe3d69013dc2f00df32b9c8f90adf21a91",
            "pcm": "4ecb6e47508c46f6edda12f0921403250489cdca878889d357fb988d57cd2598"
        },
        {
            "observation": 392186908,
            "observer": "3e2411bd14beafe81347930b6140fdf1d7d4e4d82587c467106533805cf2fa24",
            "observed": "2026-08-17",
            "created": "2026-08-17",
            "url": "https://www.inaturalist.org/observations/392186908",
            "sound": "2123398.m4a?1786997970",
            "license": "cc-by",
            "attribution": "(c) Andrea, some rights reserved (CC BY)",
            "original": "8efafb8e8084e6f4d0501703f6f155e28ac534858a18b52be14b4a8ebb895af6",
            "pcm": "5105c931b9ff74736c5970e8794e0807bf741f1f399a8ad89d30ffce198ae39b"
        },
        {
            "observation": 391658549,
            "observer": "a5a99b0c99b7f7b31606811958d7206ab56da9abf394c5eb2505321e8d208a1c",
            "observed": "2026-08-16",
            "created": "2026-08-16",
            "url": "https://www.inaturalist.org/observations/391658549",
            "sound": "2121068.m4a?1786862576",
            "license": "cc-by",
            "attribution": "(c) Zheng-An Wang, some rights reserved (CC BY)",
            "original": "970e9bc35cf5d4875328fdac0d9a0a2ecd0e664a97327c9ace9f6d9c9867e9a3",
            "pcm": "c7382a54643e7c418bff164c4652675d9258e18e7f0562f5d95aeb3a8c3ac877"
        },
        {
            "observation": 391632345,
            "observer": "5b9e844750ef71f862db278b554bc51bfc09340a54cb699805fb2494d894706f",
            "observed": "2026-08-16",
            "created": "2026-08-16",
            "url": "https://www.inaturalist.org/observations/391632345",
            "sound": "2120894.wav?1786852619",
            "license": "cc-by",
            "attribution": "(c) FUKUDA Kazuhito 福田一人, some rights reserved (CC BY)",
            "original": "b3c92f8994638e1b7afc5b2ff9bfad501112fe6056ed42157a4ce13151925c0d",
            "pcm": "64d2e693b28dac661d786a7baa902f06d0a888f60e56e08e506ec9f64e145be9"
        },
        {
            "observation": 391444694,
            "observer": "81189218246504f4d2f6504ed14eef8484a75bf1c80f7fe620dce6b717efa84a",
            "observed": "2026-08-15",
            "created": "2026-08-15",
            "url": "https://www.inaturalist.org/observations/391444694",
            "sound": "2120118.m4a?1786809626",
            "license": "cc-by",
            "attribution": "(c) arctic1129, some rights reserved (CC BY)",
            "original": "ea3cf59ff6a77befbffc0aeef1a580cb358ae97db38836e7aebe06837a3edffd",
            "pcm": "d104a9845504403bd6fc825b15588cc02f8d50fff20ae5ba911fa5528469a414"
        },
        {
            "observation": 391422585,
            "observer": "42fc169266becc6dbe686b7301e0d4acb57f072b97033e947332f643a6d78a48",
            "observed": "2026-08-12",
            "created": "2026-08-15",
            "url": "https://www.inaturalist.org/observations/391422585",
            "sound": "2119987.wav?1786804235",
            "license": "cc-by",
            "attribution": "(c) Wich’yanan (Jay) Limparungpatthanakij, some rights reserved (CC BY)",
            "original": "4cb95d1198fa2ebcdaa27df900b0364211bcc0b63358c899a2bce9287098a070",
            "pcm": "a3c87cab99b01be45dd236a87acc7e1b917f8357275e5c64d2bf6365f32fac25"
        },
        {
            "observation": 391213535,
            "observer": "accb70606f5cc6daf25ed7cc8d78dd194771b26b0f9b7ce67af1df9217b0e7b5",
            "observed": "2026-08-14",
            "created": "2026-08-14",
            "url": "https://www.inaturalist.org/observations/391213535",
            "sound": "2118918.m4a?1786738591",
            "license": "cc-by",
            "attribution": "(c) Michael Grundner, some rights reserved (CC BY)",
            "original": "adb649e86a1ad9fd41b8127a2054471f6761fa0f3a7b592887cbb2eddadbb991",
            "pcm": "e0ccc59bdf23c5b121af0e23e3575c9d75e97e1898b5b11dd98c564f27d496d7"
        },
        {
            "observation": 391119486,
            "observer": "e97aeee1aec91d3fd7b6a0e6ac4c7f3c0b97dc10e04842dd86b76c8a7194b6c1",
            "observed": "2026-08-14",
            "created": "2026-08-14",
            "url": "https://www.inaturalist.org/observations/391119486",
            "sound": "2118481.m4a?1786715797",
            "license": "cc-by",
            "attribution": "(c) Brandon Corder, some rights reserved (CC BY)",
            "original": "e633983a29b9ebc04437c555818178f0fa0603b3985636c8c5dd1fe11be42863",
            "pcm": "ad46e3c9b1f3d2e83f44c6500247386625d32b60176abd56f0a6d64274136ee7"
        },
        {
            "observation": 391064076,
            "observer": "6b33415703b10153d7335698fe6823963be905e1424191c98106a1dfa9906c70",
            "observed": "2026-08-14",
            "created": "2026-08-14",
            "url": "https://www.inaturalist.org/observations/391064076",
            "sound": "2118180.m4a?1786694229",
            "license": "cc-by",
            "attribution": "(c) Christoph Moning, some rights reserved (CC BY)",
            "original": "7dd2a7725aad96dce0c0290a2ac527ec202e98855cbc741314b2f897a803f406",
            "pcm": "4ab75db0bef93aabb6706059296d3275e7e7b1b145e12c55b6d1c20f0fec734b"
        },
        {
            "observation": 391041667,
            "observer": "d78b4da729a6a6be87362bd5ce340c3f7a5b51b680c6939a6d7890746529efb7",
            "observed": "2026-08-13",
            "created": "2026-08-14",
            "url": "https://www.inaturalist.org/observations/391041667",
            "sound": "2118060.m4a?1786683477",
            "license": "cc-by",
            "attribution": "(c) Skyler Principe, some rights reserved (CC BY)",
            "original": "d8708945daf202f739aeb61e3f1827b3442a0425c67c935ddb1bec15ee026ca8",
            "pcm": "4ff6ff750e81f5a13cc3d4703bcb9cba2bdc9e29f442fcd5c29ed9ca80c4a115"
        },
        {
            "observation": 390930106,
            "observer": "62d916e011d4e69493521e0be0903bd80e7a8542d5606cda1e03edb7bf0d1a7b",
            "observed": "2026-08-13",
            "created": "2026-08-13",
            "url": "https://www.inaturalist.org/observations/390930106",
            "sound": "2117581.m4a?1786650110",
            "license": "cc-by",
            "attribution": "(c) Vasco Henrique Oliveira Fonseca, some rights reserved (CC BY)",
            "original": "8fa0089a41cb9e54b1483a85ebe0ac173b11256cda63d22abdd334af3f5c6eee",
            "pcm": "5d08a84a5b7ca7f8f7db60d7002c79d967fd79dd0fca21272cb51a077a65fac2"
        },
        {
            "observation": 390805423,
            "observer": "9a30b07eb503c575a59ff8229714208ac744ec8e2be459064e0ec511981d2237",
            "observed": "2026-08-13",
            "created": "2026-08-13",
            "url": "https://www.inaturalist.org/observations/390805423",
            "sound": "2116918.m4a?1786617128",
            "license": "cc-by",
            "attribution": "(c) David Pereira, some rights reserved (CC BY)",
            "original": "7a5ba719d24f63c4a24154406683b1bf52c79079e41b1da5547790f0545c49f7",
            "pcm": "c22a84a4e65ce97b4b88f96a1bbca355b14341e705e44e688a1693fbc861409f"
        },
        {
            "observation": 390720240,
            "observer": "f1c92a451cc36fe4c6c65d1d0864dfc080ed92c98aacc5b2598179bc08a5da51",
            "observed": "2026-08-12",
            "created": "2026-08-12",
            "url": "https://www.inaturalist.org/observations/390720240",
            "sound": "2116456.m4a?1786582309",
            "license": "cc-by",
            "attribution": "(c) Claire Herzog, some rights reserved (CC BY)",
            "original": "dba38c2f2549ed68864ac854bc7692a69bf6cd4e483b32765ae4242316020a96",
            "pcm": "ff8b83910dec1a2c1726341ef9ac8c555561e29a5bdbaab2c407fa3ae51508c2"
        },
        {
            "observation": 390686597,
            "observer": "3725715e2f303c2210c16596d5a6bdacf19f173d7df42eb0c8f3d4627f347059",
            "observed": "2026-08-09",
            "created": "2026-08-13",
            "url": "https://www.inaturalist.org/observations/390686597",
            "sound": "2116204.m4a?1786572736",
            "license": "cc-by",
            "attribution": "(c) Jean-Silouane Rebours, some rights reserved (CC BY)",
            "original": "5b16bdbbb5a5f7feb89ebea192978a1c819e583e3b472879bef31e968dbfdce5",
            "pcm": "3b1cec5c2b239a0fd3ae92553d9f7c576e844b270f752dd3840eac03bfad0c14"
        },
        {
            "observation": 390270740,
            "observer": "e9954a68e3e084529dced729fe712646d163f45d51ef641814180de345a7f479",
            "observed": "2026-08-10",
            "created": "2026-08-11",
            "url": "https://www.inaturalist.org/observations/390270740",
            "sound": "2114502.m4a?1786453312",
            "license": "cc-by",
            "attribution": "(c) Kyle Elshoff, some rights reserved (CC BY)",
            "original": "dabbd9c8ec5024f2e1ca2f31f2a6b8f4ff8151ceb4a028006a1ec7d066b20fa8",
            "pcm": "d25dd34cb5a2dbcd4db69ddf12ebae4cb179ca63326ea56e30963675143d51af"
        },
        {
            "observation": 389884426,
            "observer": "2b016b8b1551177270baf34303f7169e98514d31521cf068813f559f7450f0d9",
            "observed": "2026-08-09",
            "created": "2026-08-09",
            "url": "https://www.inaturalist.org/observations/389884426",
            "sound": "2112456.m4a?1786331120",
            "license": "cc-by",
            "attribution": "(c) Tracee, some rights reserved (CC BY)",
            "original": "4b228594b2388754be179235f21afb49ceee017e9907259fdee52efa22ea7423",
            "pcm": "adfefb87fd9353bd02b28776a167805c3de82f7e39ed159ac2734771bf91e732"
        },
        {
            "observation": 389459940,
            "observer": "c14dd10749ccc6b3b57d0446f5ff82368c69c2e69f8e0a50b26d7abde81e604b",
            "observed": "2026-08-05",
            "created": "2026-08-08",
            "url": "https://www.inaturalist.org/observations/389459940",
            "sound": "2110637.mp3?1786224313",
            "license": "cc-by",
            "attribution": "(c) Ghostomelon, some rights reserved (CC BY)",
            "original": "baa29fd4b03104333b9dfc47278d08a354628cd2695acb7c7a8c6d28fea6e5a5",
            "pcm": "f52e305e6654444e95c12180b0658ad710e358905ec137a0335eb04a9a26f237"
        },
        {
            "observation": 389416354,
            "observer": "41ac9f4b6edb4de8be1a0542d145603d7f2dc2aa8d878691d750860653647eeb",
            "observed": "2026-08-08",
            "created": "2026-08-08",
            "url": "https://www.inaturalist.org/observations/389416354",
            "sound": "2110507.m4a?1786215403",
            "license": "cc-by",
            "attribution": "(c) Carrie Seltzer, some rights reserved (CC BY)",
            "original": "25dd943f8d8395cd275469079cda6d5cc01a791c512ac840c3dbbc93d89719fb",
            "pcm": "c7c88bfc0992b4b31932b5a23bed5b691f8a3a5081dee36a836b324e09dbd3a7"
        },
        {
            "observation": 388665794,
            "observer": "caa52a6d587175db7c6f59a63eb9c3896693a039f9e5209a34c9301ac3e86241",
            "observed": "2026-08-05",
            "created": "2026-08-05",
            "url": "https://www.inaturalist.org/observations/388665794",
            "sound": "2107516.m4a?1786030759",
            "license": "cc-by",
            "attribution": "(c) Eric Schmidt, some rights reserved (CC BY)",
            "original": "51dc5e0b3d2faf9036ded770d8f5e968cd1795eef0e1c0d93e9ba3ca5a3fa23c",
            "pcm": "08ce5d71ec909c25948fd4df23a230ddfb70546b1b804255630e0abfb5bb1515"
        },
        {
            "observation": 388644400,
            "observer": "5afb82a4cde332661532fe683e8b62d9a140cab5652a32ae9a286971ee4d9f4e",
            "observed": "2026-08-05",
            "created": "2026-08-05",
            "url": "https://www.inaturalist.org/observations/388644400",
            "sound": "2106799.mp3?1785982669",
            "license": "cc-by",
            "attribution": "(c) Scott Harris, some rights reserved (CC BY)",
            "original": "da73304e53803da767abf9a56f6a8234062324123eca8ecc628d16e0d835a5a1",
            "pcm": "bb7dfb8813adda3ec79e1d8822d79d87272f1e131bc671498f37a0ad8da60052"
        },
        {
            "observation": 388337544,
            "observer": "bb16a086272bdae8ec4bedda8393ce4c1d74900b1ea38f2c718e621d4fa6d2e1",
            "observed": "2026-08-04",
            "created": "2026-08-04",
            "url": "https://www.inaturalist.org/observations/388337544",
            "sound": "2104714.m4a?1785890314",
            "license": "cc-by",
            "attribution": "(c) Mary, some rights reserved (CC BY)",
            "original": "aef210ee6f77da28498c29e2f274d8961442ed48ea7c6c5439a9722985a0c6d9",
            "pcm": "7032b87c8daad3280dd1dc70be5f78c36c6e8af0f9576af8d44db41d1fe228cd"
        },
        {
            "observation": 388335129,
            "observer": "65a192265b1626704395a6f70f2b9981de7a353d6f0dd5a094e07bf7615121ad",
            "observed": "2026-08-05",
            "created": "2026-08-05",
            "url": "https://www.inaturalist.org/observations/388335129",
            "sound": "2104687.mp3?1785889168",
            "license": "cc-by",
            "attribution": "(c) ITÔ, Hiroki, some rights reserved (CC BY)",
            "original": "351a4d1220d7f995bbf760cfe30ee2ebcafaa6470debb5627f23d45fefde8c71",
            "pcm": "07bbf371db72c49acb73aaac5d7860f0c9627b3abd3b606a848a056271099a60"
        },
        {
            "observation": 388246285,
            "observer": "2490b27d9e16cb2103fcc2bb6f923dfb9a9cfd31450b2e942ece9b36863a0bbf",
            "observed": "2026-08-03",
            "created": "2026-08-05",
            "url": "https://www.inaturalist.org/observations/388246285",
            "sound": "2104230.wav?1785867970",
            "license": "cc-by",
            "attribution": "(c) Licheng Shih，保留部份權利CC BY",
            "original": "2799ada7dcf644fc4480d2ed896e046c068f6e319b70987892f210c0bfbfba34",
            "pcm": "951b115eba80ea79cdc005fdf5a32bf2db6c46c07ec64338c60e832e421f9de2"
        },
        {
            "observation": 387913326,
            "observer": "d3571a3dbcf9c1642f5e69876114d9d85961ea3d5137427478949a3e3f208a9b",
            "observed": "2026-08-02",
            "created": "2026-08-03",
            "url": "https://www.inaturalist.org/observations/387913326",
            "sound": "2102308.wav?1785775744",
            "license": "cc-by",
            "attribution": "(c) Cecil Smith, some rights reserved (CC BY)",
            "original": "f16c2fd1cacd75b4e7abbe81a8f71cd50d0fd930f2e6d838ecf40a9ffcdae0c5",
            "pcm": "3144d31ae9964922612f57014db2f9ccb9fafc6d1a73a6138fb1c1f19386db2d"
        },
        {
            "observation": 387720585,
            "observer": "46943769007f26266aeadb14f5a9b893190665c0196f5774bd21acdda993d792",
            "observed": "2026-08-02",
            "created": "2026-08-02",
            "url": "https://www.inaturalist.org/observations/387720585",
            "sound": "2101362.m4a?1785715384",
            "license": "cc-by",
            "attribution": "(c) Donna Bennett, some rights reserved (CC BY)",
            "original": "acc1515aa624d0e690fae6fca66e630eebbb1e2f944b5e297e05f1b8d0bd269b",
            "pcm": "24971655aca9dc3c137c0443edd08a183f3a66bd999c92d911e1254149137b4a"
        },
        {
            "observation": 387521050,
            "observer": "716a7d5b62608768cd3113079b5f4aebc98ca8a556eb25c7b9d2e879d66ff692",
            "observed": "2026-08-02",
            "created": "2026-08-02",
            "url": "https://www.inaturalist.org/observations/387521050",
            "sound": "2100407.m4a?1785677070",
            "license": "cc-by",
            "attribution": "(c) Luis Ángel Niño Barreat, some rights reserved (CC BY)",
            "original": "4f5b37966575b7c5b0004a82500384fd5d75709b71083c387db6e3533d1e3670",
            "pcm": "bae69b80aa436b460ee4cd44d5c8cf89d2927b26acb65c716a815ea0b23bca67"
        }
    ]
}
# fmt: on
