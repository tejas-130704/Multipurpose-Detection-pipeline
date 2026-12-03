"""PPE backends. Contract for every backend:
    infer(frame_bgr) -> {"person_found": bool, "scores": {component: 0..1}}
Swap LLMBackend for a local one (SAM3, YOLO, local VLM) without touching the stream code."""
import base64, json, os, re
import cv2, requests
from dotenv import load_dotenv
load_dotenv()


# component key -> what the model must look for (edit freely; left/right = the PERSON's own side)
COMPONENTS = {
    "helmet": "hard hat / safety helmet on the head",
    "safety_glasses": "safety glasses or goggles over the eyes",
    "face_mask": "face mask covering nose and mouth",
    "ear_protection": "ear muffs or ear plugs",
    "jacket": "hi-vis safety jacket or vest",
    "gloves_left": "protective glove on the person's LEFT hand",
    "gloves_right": "protective glove on the person's RIGHT hand",
    "boots_left": "safety boot on the person's LEFT foot",
    "boots_right": "safety boot on the person's RIGHT foot",
}
# display rows: (label, component keys). Pairs become one row with an n/2 count.
GROUPS = [("Helmet", ["helmet"]), ("Glasses", ["safety_glasses"]), ("Mask", ["face_mask"]),
          ("Ear prot.", ["ear_protection"]), ("Jacket", ["jacket"]),
          ("Gloves", ["gloves_left", "gloves_right"]), ("Boots", ["boots_left", "boots_right"])]


def build_prompt():
    items = "\n".join(f'- "{k}": {v}' for k, v in COMPONENTS.items())
    example = ", ".join(f'"{k}": 0.0' for k in COMPONENTS)
    return (
        "You are a PPE compliance checker. Look ONLY at the person closest to the camera "
        "(the largest person in the image) and ignore everyone else.\n"
        f"For each component, give the confidence (0.0-1.0) that it is being WORN correctly:\n{items}\n"
        "Rules: worn -> above 0.7; clearly not worn -> below 0.3; cannot tell (hidden, out of frame, "
        "too small) -> between 0.3 and 0.7. Left/right are the person's own left/right.\n"
        'If no person is visible set "person_found" to false.\n'
        f'Reply with JSON only, no other text: {{"person_found": true, "scores": {{{example}}}}}')


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {(text or '')[:150]!r}")
    d = json.loads(m.group(0))
    sc = d.get("scores", d)
    def num(v):
        try: return min(1.0, max(0.0, float(v)))
        except (TypeError, ValueError): return 0.5          # missing / bad value -> unsure
    return {"person_found": bool(d.get("person_found", True)),
            "scores": {k: num(sc.get(k)) for k in COMPONENTS}}


class PPEBackend:
    def prepare(self):
        """No-op by default; backends with compilation/download override this."""
        pass

    def infer(self, frame_bgr):
        raise NotImplementedError


DEFAULT_MODEL, DEFAULT_BASE_URL = "google/gemma-4-31B-it", "https://api.simplismart.live"


class LLMBackend(PPEBackend):
    """Any OpenAI-compatible vision endpoint (Simplismart). Configured by LLM_MODEL / LLM_BASE_URL / LLM_API_KEY in .env."""

    def __init__(self, model=None, api_key=None, base_url=None, max_side=768, timeout=60, prompt=None, parse_fn=None,
                 json_mode=None, max_tokens=600):
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/") + "/chat/completions"
        self.key = api_key or os.environ.get("LLM_API_KEY", "")
        self.max_side, self.timeout = max_side, timeout
        self.prompt, self.parse_fn = prompt or build_prompt(), parse_fn or parse
        self.max_tokens = max_tokens
        # None → auto (try JSON mode first, fall back on 400/422); True/False → force that mode
        self._json_mode = json_mode

    def prepare(self):
        if not self.key:
            raise SystemExit("LLM_API_KEY is not set. Copy .env.example to .env and fill in LLM_API_KEY.")

    def _post(self, img, json_mode):
        return requests.post(self.url, timeout=self.timeout, headers={"Authorization": f"Bearer {self.key}"},
                             json={"model": self.model, "temperature": 0, "max_tokens": self.max_tokens,
                                   **({"response_format": {"type": "json_object"}} if json_mode else {}),
                                   "messages": [{"role": "user", "content": [
                                       {"type": "image_url", "image_url": {"url": img}},
                                       {"type": "text", "text": self.prompt}]}]})

    def infer(self, frame):
        s = self.max_side / max(frame.shape[:2])
        if s < 1:
            frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
        img = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        if self._json_mode is False:
            r = self._post(img, json_mode=False)           # caller forced raw text mode
        else:
            r = self._post(img, json_mode=True)
            if r.status_code in (400, 422):                # server rejected JSON mode: retry once without it
                r = self._post(img, json_mode=False)
        if not r.ok:                                       # surface the provider's real reason (401 key, 429 limit...)
            try:
                err = r.json()
                msg = err["error"]["message"] if isinstance(err.get("error"), dict) else err.get("detail") or err.get("error") or r.text[:150]
            except Exception:
                msg = r.text[:150]
            e = RuntimeError(f"{r.status_code}: {msg}")
            ra = r.headers.get("Retry-After", "")
            e.retry_after = float(ra) if ra.replace(".", "", 1).isdigit() else None
            raise e
        return self.parse_fn(r.json()["choices"][0]["message"]["content"])


def add_llm_args(ap):
    """Arguments shared by every pipeline that calls the VLM."""
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL", DEFAULT_MODEL),
                    help="VLM model name (default: LLM_MODEL from .env)")
    ap.add_argument("--max-side", type=int, default=768, help="resize long side before sending to VLM")
    return ap


def add_backend_args(ap):
    """Add backend and person detection arguments to an ArgumentParser."""
    add_llm_args(ap)
    ap.add_argument("--person-mode", choices=["crop", "gate", "off"], default="crop",
                    help="crop to person, gate on person, or off (default: crop)")
    ap.add_argument("--crop-pad", type=float, default=0.15,
                    help="fractional padding added to person crop (default: 0.15)")
    ap.add_argument("--det-conf", type=float, default=0.45,
                    help="person detector confidence threshold (default: 0.45)")
    return ap


def build_backend(args):
    """Factory to instantiate PPEBackend according to CLI args."""
    inner = LLMBackend(model=args.model, max_side=args.max_side)
    person_mode = getattr(args, "person_mode", "crop")
    if person_mode == "off":
        return inner

    from person_stage import PersonCropBackend
    from person_detector import Config, PersonDetector
    det_conf = getattr(args, "det_conf", 0.45)
    crop_pad = getattr(args, "crop_pad", 0.15)
    detector = PersonDetector(Config(confidence=det_conf, workspace_gb=1))
    return PersonCropBackend(inner=inner, detector=detector, mode=person_mode, pad=crop_pad)
