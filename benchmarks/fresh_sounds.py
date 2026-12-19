"""A frozen panel of post-release iNaturalist wildlife recordings.

Reference: https://api.inaturalist.org/v1/docs/ (GET /observations)
2026-12-19 snapshot. Research grade, sounds=true, d1=2026-05-01,
d2=2026-11-01, order_by=id, order=asc. First 120 CC0 or CC BY candidates
for each iconic taxon, supplemented for Insecta with the first 150 CC0
candidates. Take the first 14 sound-only observations per taxon with a CC0
first recording, one per observer globally, in the order below. Require
creation after 2026-04-02, >0.2 s of audio, and at most 12 MiB per file.
Labels are the community's observation taxon. The sound may contain other
animals or begin before the target vocalization. Dates are observer-reported.

Visit https://www.inaturalist.org/observations/{id} for the source records.
The manifest holds observation ID, observation date, sound URL suffix and
original SHA-256. No observation metadata goes into the model.
"""

import hashlib
import io
import wave
from pathlib import Path
from urllib.request import urlopen

import av

# fmt: off
RECORDINGS = {
    "Bird": [
        (357078397, "2026-05-01", "1916603.m4a?1777613231", "f8b4b100282d7c554dd63173843e30191627cb7b058ecddeb5e3f403e53514bc"),
        (357101479, "2026-05-01", "1916829.m4a?1777622175", "666cbb21c9f56a8ab346ac82cea59fa0ff815bb05b6615fffd2d03bf8bbbf78a"),
        (357130055, "2026-05-01", "1917138.wav?1777636300", "9fefa77a283dd3336b18c4fba8028b092eeadeef5e0f0c908ac63d69fd565851"),
        (357138551, "2026-05-01", "1917212.wav?1777638535", "f0a982e160500968cc49c3ef79607c1db03b7d546048a1274012889e976fd3b1"),
        (357151238, "2026-05-01", "1918137.m4a?1777662043", "f733ebba91b01b31cb0db02bb2bb7cf0c1fb081b70a220fe0133492df2ae63ed"),
        (357153398, "2026-05-01", "1917238.mp3?1777639453", "c645e8ad14087b9015306d0ee13ab3df38190e3ff215a26300ed90d9495f6732"),
        (357156424, "2026-05-01", "1917279.m4a?1777640334", "0c8fcba25b14c797366a12a863720d307b3c69b27c25845e6128e3afaaac3306"),
        (357162211, "2026-05-01", "1917349.wav?1777641853", "46ea14686182ea09c2a96388f219a2c6653ba401a839bc7d427001cd15ebdf92"),
        (357170749, "2026-05-01", "1917440.m4a?1777643894", "05c6a617b1b1b27a4d8d382df34e6e822aaa20cdf84a3cce0eb88f713ab5dcb7"),
        (357183760, "2026-05-01", "1917546.m4a?1777646695", "fabcd8a4c40595371d302b67a417be3e52c356aeced2348daebd71e60d3b8e30"),
        (357193222, "2026-05-01", "1917611.wav?1777648507", "e9aa8cdfe8723cbe9469f35db6d57b1a0ef89c33333b1b897637ba6dfe16006b"),
        (357197767, "2026-05-01", "1917640.wav?1777649320", "76a438a4976bf4d392e4b585f3a8c8d76fa928a6b5c0e4d0b9933bf844d80f2b"),
        (357264558, "2026-05-01", "1918107.m4a?1777661438", "1015be3ae3201209f2b98d82fc197f86fcaafef95543351a25f3660915d16b73"),
        (357267346, "2026-05-01", "1918131.wav?1777661903", "af283b0b15e711e14bc4ca162dd7062638e8efc88b0dccda60911701ea6449a6"),
    ],
    "Amphibian": [
        (357139997, "2026-05-01", "1917128.m4a?1777635943", "d2fb280295dfa782c3a6d39157f4f1f5d34fc16763215fb4ad127adc394bed41"),
        (357256788, "2026-05-01", "1918028.m4a?1777660023", "23c70e1686197c1898a17fb6cf7a8a3cd091f6a3055f212309abcfc560ae4725"),
        (357360530, "2026-05-01", "1919056.m4a?1777682288", "ae71a96f1356933e528cfe91e6bbc170d2eb8a74ee67089a0bfd496435407653"),
        (357363157, "2026-05-01", "1919077.m4a?1777682939", "6712fca717a614454dba99f5bd458eef84db7ec546a3af11ce3862711fce10f1"),
        (357653352, "2026-05-02", "1921432.m4a?1777753475", "20d095449a4595318c8c32593b63190780841913fa995a8e8c8bdda8ab0006ae"),
        (357730071, "2026-05-02", "1921903.m4a?1777767812", "ddf47e0a1dee3f7b1e97e8f45f0ad2db108ec0ad25a6c2e010125a70a1203c04"),
        (358296948, "2026-05-03", "1926523.m4a?1777905230", "e94172230fbf0147984f772715d2804086ea614743a22a879ce5d62f7ea09ae8"),
        (358699936, "2026-05-04", "1929332.wav?1778008572", "b8bd5f75898968777f99c3f795159f47c7e6f25e3ae31dfe64c4c8c7dc80660b"),
        (359297479, "2026-05-07", "1933821.m4a?1778181963", "33399da44a356e863aa4f4efcf1738a59590eef9af9fefde3576a6340746e65e"),
        (359380711, "2026-05-07", "1934398.m4a?1778201924", "9c2823e379e1783c0bd9e69efa2d092ef4432f26044f0c098c18266e29ffdc2c"),
        (359997290, "2026-05-09", "1939141.m4a?1778363528", "94c2de5032acfba8564e6e56b2a512ad288add551f6ad6232510aac945fae24b"),
        (360070863, "2026-05-10", "1939711.m4a?1778379521", "3e78f09f7d0f830484d566c9dc64f40fb9fa82adb589065ead7541d4a2f17911"),
        (360360203, "2026-05-10", "1941962.m4a?1778444057", "4f2baa391bb9289d71a6742474cb9fd38788ddeafe1449dc07e4c2aad46d28b5"),
        (360413658, "2026-05-10", "1942394.m4a?1778453885", "1301663f8c1390600f96eafee9a6739a332aefbe7546b62b28df8b469c633bab"),
    ],
    "Insect": [
        (357099566, "2026-05-01", "1916810.m4a?1777621495", "50d5cef67d63662c655e421d7ae05a5fcd2de31e6f94cb9a5d4ce9d4215c1233"),
        (358243607, "2026-05-04", "1926088.wav?1777890533", "f61855a0a64cf3029ce8656f7607403ad9498fb82b672d00834f2e9d9e2a74f6"),
        (362744635, "2026-05-18", "1960133.m4a?1779113068", "ed2d4c92190cd64c8a9db778ad92083354fff6a528913ef4d6a244ce5828ac39"),
        (366571406, "2026-05-30", "1989339.m4a?1780123010", "a59ac2ace8d76bf9430a83620a047a61af016129911af12c5accadc8f3439728"),
        (366598257, "2026-05-30", "1989524.wav?1780133297", "27022609c4710e6b1ae0d3c7308cfb6dc4b74d84ccab7847078ff68d80ffced5"),
        (367087167, "2026-05-31", "1993178.wav?1780244186", "fc96104865cae089c6cbe34bb78cb5843ce4af9cdfaaaaeb640ba6f3466314cf"),
        (367483134, "2026-06-01", "1995643.m4a?1780337097", "60ce6ac4e1d8b14e105b78d7c0095673b91f08abda338ac00ff597c26fa5fe6e"),
        (367551662, "2026-06-01", "1996016.m4a?1780351282", "b51f0de95a81655557cfa38ff414e60a2c16bcdfcebd168ac61fe40e1b53265f"),
        (377011318, "2026-06-30", "2051249.mp3?1782867047", "91364141d47d8dc31ce077b1ffdb2e2668de8b348d19b17f7acbea31005cbb29"),
        (377761502, "2026-07-03", "2054916.m4a?1783093553", "18c88e732104ba73ebc0309ec732944304806aa4437cbdce79d471d481e5ea90"),
        (379013806, "2026-07-07", "2060796.m4a?1783414260", "4cd904d04c55401307ee0a03bd1a6b5820ca766a29f2574d24636d8c7ca1772c"),
        (379327345, "2026-07-08", "2062284.mp3?1783504157", "7e972a29d7e11c6ab26bc5401e29755675be0ba659b43c4072aca15b222791e1"),
        (379452683, "2026-07-08", "2062870.m4a?1783535747", "c0d71d1408de4c7a72785e0e0e196e22e5a9382ee20087c76c8de06eb00ae0cd"),
        (380096457, "2026-07-10", "2065960.wav?1783713483", "0f86516b628748c4baa5b8e73a94ea1a7a248589afba43c084f288f951e6e22f"),
    ],
}
# fmt: on


def _download(cache, suffix, digest):
    raw = cache / (suffix.split(".")[0] + ".bin")
    if raw.exists():
        data = raw.read_bytes()
    else:
        with urlopen(f"https://static.inaturalist.org/sounds/{suffix}", timeout=60) as source:
            data = source.read(12 * 1024**2 + 1)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected audio bytes for {suffix}")
    if not raw.exists():
        raw.write_bytes(data)
    return data


def _clip(data, target, *, seconds=5):
    rate = 16000
    limit = seconds * rate * 2
    samples = bytearray()
    resample = av.AudioResampler(format="s16", layout="mono", rate=rate)
    with av.open(io.BytesIO(data), options={"protocol_whitelist": "pipe"}) as stream:
        for frame in stream.decode(audio=0):
            for chunk in resample.resample(frame):
                samples.extend(chunk.to_ndarray().astype("<i2").tobytes())
            if len(samples) >= limit:
                break
        for chunk in resample.resample(None):
            samples.extend(chunk.to_ndarray().astype("<i2").tobytes())
    with wave.open(str(target), "wb") as wav:
        wav.setnchannels(1)
        wav.setframerate(rate)
        wav.setsampwidth(2)
        wav.writeframes(samples[:limit])


def build(cache: Path) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, records in RECORDINGS.items():
        for obs, _date, suffix, digest in records:
            filename = digest + ".wav"
            _clip(_download(cache, suffix, digest), cache / filename)
            rows.append(
                {
                    "source": "iNaturalist audio",
                    "id": str(obs),
                    "group_id": str(obs),
                    "files": [filename],
                    "questions": {
                        "classify": {
                            "type": "choice",
                            "instructions": "Which animal group is making the main sound in this wildlife recording?",
                            "criteria": dict.fromkeys(RECORDINGS),
                            "label": label,
                        }
                    },
                }
            )
    return rows
