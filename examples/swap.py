"""Two color classifiers get 3/4 right. Find the new error without downloading weights."""

import base64
import json
from io import BytesIO

from PIL import Image

from mmev import MMev
from mmev.audit import audit
from mmev.evaluation import labeled


def swatches():
    for light, intensity in (("bright", 240), ("dim", 80)):
        for color, rgb in (("red", (intensity, 0, 0)), ("blue", (0, 0, intensity))):
            buffer = BytesIO()
            Image.new("RGB", (64, 64), rgb).save(buffer, "PNG")
            yield labeled(
                {
                    "input": {
                        "type": "image",
                        "mime_type": "image/png",
                        "data": base64.b64encode(buffer.getvalue()).decode(),
                    },
                    "pair_id": light,
                    "questions": {
                        "light": {
                            "type": "choice",
                            "instructions": "Which color is the light?",
                            "criteria": {"red": "", "blue": ""},
                            "label": color,
                        }
                    },
                }
            )


def detector(channel):
    def score(parts, question):
        red, _, blue = parts[0].getpixel((32, 32))
        # Each detector uses one channel and assumes the opposite color below its cutoff.
        margin = red - 128 if channel == "red" else 128 - blue
        return {"red": margin / 10, "blue": 0.0}

    return MMev.from_scorer(channel, score, modalities=["image"])


if __name__ == "__main__":
    before = audit(detector("red"), swatches())
    after = audit(detector("blue"), swatches(), against=before)
    print("Baseline accuracy", before["summary"]["accuracy"])
    print("Candidate accuracy", after["summary"]["accuracy"])
    print(json.dumps(after["comparison"], indent=2))
    print("Candidate pairs", after["pairs"])
