"""Tiny VLM prompt and strict-JSON parser for desk work-activity checks."""
import json
import re

# Talking about work and talking socially look the same on camera; per the product definition both count as "not working".
PROMPT = """Inspect ONLY the person in this cropped image. Decide if they are actively working.

Definitions:
* true ("working"): busy with a work task — looking at or using a computer/laptop, writing or reading documents, operating equipment or tools, or attending a work discussion at the desk.
* false ("not working"): using a mobile phone, talking or chatting with someone, eating or drinking, sleeping or resting, watching videos, looking around idle, or walking around.
* null: cannot tell (hands hidden, person turned away, too small, or blurry) — never guess.

Rules:
* Judge only the person in the image.
* Reply with compact valid JSON only, no Markdown and no explanation:
{"working":true} or {"working":false} or {"working":null}"""


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {(text or '')[:120]!r}")
    d = json.loads(m.group(0))
    if not isinstance(d, dict) or "working" not in d:
        raise ValueError(f"missing 'working' key in reply: {d!r}")
    v = d["working"]
    if v is not None and type(v) is not bool:
        raise ValueError(f"invalid 'working' value: {v!r}")
    return v
