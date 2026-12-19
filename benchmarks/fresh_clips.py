"""Wikimedia Commons video, first two seconds of recent bird and rail scenes.

Small curated stress test. Search Commons for videos titled with train, bird,
duck, chicken and other bird names. Retain real April–October 2026 recordings
with a post-April-2 DateTimeOriginal, a visible relevant scene, accessible
240p VP9 rendition and at least two seconds of footage. Freeze ten per
category before inference. Label by the source recording's subject. This
tests scene recognition, not temporal reasoning or action recognition.

Attribution and license per file: https://commons.wikimedia.org/?curid=PAGEID
Only the metadata is distributed. Derived silent clips stay in the local cache.
"""

import hashlib
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen

# Commons page ID, date, license, subject, source path, SHA-256 of first 400kB.
CLIPS = (
    (
        190613408,
        "2026-04-24",
        "CC BY-SA 4.0",
        "Rail transport",
        "3/37/Station_RER_-_Br%C3%A9tigny_-_Passage_Train_R%C3%A9mi_%28BB_7200_%2B_Corail%29_-_%28Br%C3%A9tigny-sur-Orge%2C_FR91%29_-_24-04-2026.webm",
        "2d8f2da16ffb29a2aa30c7d4af58df93119f78b842c00c53d7277267ebf60070",
    ),
    (
        191005866,
        "2026-05-02",
        "CC BY 4.0",
        "Birds",
        "c/c7/Eastern_spot-billed_duck_and_ducklings_inShinsui_Ryokudo_greenway_canal.webm",
        "447f719fa87537035ea9105b8cf438267430995d8d9c181cfc7cf8cac5db21df",
    ),
    (
        191226927,
        "2026-05-04",
        "CC BY-SA 4.0",
        "Rail transport",
        "6/6f/Ontario_Northland_930_Siemens_Charger_and_Venture_train_at_Beaty_Boulevard_Parkette%2C_May_4%2C_2026.webm",
        "5b756a100104e9aa816b9b04c51df978bacc512f59b4c0919e06b369a5f93103",
    ),
    (
        191946624,
        "2026-05-02",
        "CC BY-SA 4.0",
        "Rail transport",
        "8/82/%2820260502_173648155%29_ICE_train_passing_by_Bitterfeld.webm",
        "0537b50a6c8afd56e33ce0f08d80017737138dbbb0a438b84c100e1808af233d",
    ),
    (
        192194746,
        "2026-04-26",
        "CC BY-SA 4.0",
        "Birds",
        "e/e9/20260426_cackling_goose_ford_lake.webm",
        "98f09c67c4319f95b1f3cf692fd78077ae4ecd7bbe0166d0a86cf165edc8b130",
    ),
    (
        192273617,
        "2026-05-15",
        "CC BY-SA 4.0",
        "Birds",
        "8/80/Newly_hatched_chickens_indoors_01.webm",
        "87b240e4ca6c3e7d7ed145d6698d1653affce929f007a96e56d759b76a30314c",
    ),
    (
        192897594,
        "2026-05-24",
        "CC BY-SA 4.0",
        "Rail transport",
        "e/e6/Caltrain_655_leaving_Bayshore_station_%28May_2026%29.webm",
        "ad0fd90c7b498bc11a4a1c1607795caf490ee9c8b78c4e71e56a6b878d31a5af",
    ),
    (
        193403974,
        "2026-06-04",
        "CC BY-SA 4.0",
        "Rail transport",
        "7/77/GO_Train_No._609_on_its_way_to_Niagara_Falls.webm",
        "f5b003b2007abba31123cfdcddeb08f7cc0d1c04bcadfd86eb06e50ccbbf74fa",
    ),
    (
        194581182,
        "2026-06-11",
        "CC BY-SA 4.0",
        "Birds",
        "5/55/Birds_perched_on_a_bare_tree_in_Bidibidi_Refugee_Settlement_Zone_1%2C_Uganda.webm",
        "0ab3ec560cef54eb95a683e2673a1699c67c5884ca9179b6a88297cbb4f83b38",
    ),
    (
        195404147,
        "2026-07-09",
        "CC BY-SA 4.0",
        "Birds",
        "0/02/Birds_of_Sulaibikhat_Marine_Nature_Reserve.webm",
        "f1f371b813f7cf33720f395a4a168819b86b80e82d1bf553bc88b54eef0f909e",
    ),
    (
        195533521,
        "2026-07-10",
        "CC0",
        "Rail transport",
        "5/55/July_2026_A_Dart_Train_Comes_To_Parker_Rd%2C_Plano%2C_Tx.webm",
        "323c2c5a96ba37b44b0562502a8a675e4ae5f9a64abbdd66ee942f4018e17d6e",
    ),
    (
        195708250,
        "2026-07-15",
        "CC BY-SA 4.0",
        "Birds",
        "8/87/Rare_Shahrman_Duck_-_Kuwait%2C_Doha.webm",
        "c1df7dc37ee64b31e99df8b88631a13d68aa64db847f84b15825bbe63996f199",
    ),
    (
        195708674,
        "2026-07-15",
        "CC BY-SA 4.0",
        "Birds",
        "a/a4/Rare_white-tailed_eagle_-_Doha%2C_Kuwait.webm",
        "bc016a2ccf3abcf0a69c95e15dd273b81745592ade7a6bf38869f5e180270567",
    ),
    (
        196175878,
        "2026-07-23",
        "CC BY 4.0",
        "Rail transport",
        "1/17/20260723_ET2M_at_Klin_train_station.webm",
        "75721be404d010af8d68f2ae5d2f2fef95646b20bd3407ce3f7fb7d55f4faf90",
    ),
    (
        196250823,
        "2026-07-26",
        "CC BY 4.0",
        "Birds",
        "9/96/Sparrows_surround_a_birdbath_while_an_American_robin_bathes.webm",
        "979dadd3eef421c56a43c794119170613356cb7169727f13ca5b0895f12fadbb",
    ),
    (
        199011208,
        "2026-05-25",
        "CC BY 4.0",
        "Rail transport",
        "4/4e/D1_departing_from_Ghidighici_train_station_2026-05.webm",
        "0b433da48c4eea97b335d43c4b776f1237930a3e1e3625e1471b1332a4d0d97c",
    ),
    (
        199519607,
        "2026-09-14",
        "CC BY-SA 4.0",
        "Rail transport",
        "f/f1/Matangi_train_departing_Paremata_railway_station.webm",
        "bf2a06d43e79bb67d31a40a5a66a0c146745345753b901ae8572d2dbddc53e94",
    ),
    (
        201566760,
        "2026-10-07",
        "CC BY-SA 4.0",
        "Birds",
        "7/73/Willet_Bird_Shoal_October_2026.webm",
        "6e9ff7941b3192d4f543d76ce5d93c935608491de623c6b8c287c1ebccad47db",
    ),
    (
        201787450,
        "2026-10-09",
        "CC BY-SA 4.0",
        "Rail transport",
        "a/a5/CN_train_passing_through_St._Catharines.webm",
        "17d113929aaef244fea55d023c329652c966146ec592f5202bd73fe858872858",
    ),
    (
        202420589,
        "2026-10-28",
        "CC BY 4.0",
        "Birds",
        "0/0a/Bird_feeding_frenzy_in_the_park_in_2026_in_the_Netherlands.webm",
        "d0860db1393bfcde5c7b37848c77e4f99507baddc6d4734aae2099c369b48157",
    ),
)


def build(cache: Path) -> list[dict]:
    import av
    import imageio_ffmpeg

    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for page, date, _, subject, path, digest in CLIPS:
        source = cache / f"{page}-240"
        if not source.exists():
            time.sleep(2)
            url = (
                "https://upload.wikimedia.org/wikipedia/commons/transcoded/"
                + path
                + "/"
                + path.rsplit("/", 1)[-1]
                + ".240p.vp9.webm"
            )
            request = Request(
                url,
                headers={
                    "User-Agent": "MMev/0.5 (https://github.com/codelikeabhi/MMev)",
                    "Range": "bytes=0-399999",
                },
            )
            with urlopen(request, timeout=60) as r:
                source.write_bytes(r.read(400000))
        if hashlib.sha256(source.read_bytes()).hexdigest() != digest or date <= "2026-04-02":
            raise ValueError(f"Invalid source or date for {page}")
        dest = cache / f"{page}-240.mp4"
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-v",
                "quiet",
                "-y",
                "-i",
                source,
                "-t",
                "2",
                "-an",
                "-map_metadata",
                "-1",
                "-vf",
                "fps=8,scale=480:480:force_original_aspect_ratio=decrease:force_divisible_by=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                dest,
            ],
            check=True,
        )
        with av.open(str(dest)) as stream:
            if sum(1 for _ in stream.decode(video=0)) != 16:
                raise ValueError(f"Expected two seconds at 8 fps for {page}")
        rows.append(
            {
                "source": "Commons · video",
                "id": str(page),
                "files": [dest.name],
                "questions": {
                    "classify": {
                        "type": "choice",
                        "instructions": "Which subject best describes this video scene?",
                        "criteria": {"Birds": None, "Rail transport": None},
                        "label": subject,
                    }
                },
            }
        )
    return rows
