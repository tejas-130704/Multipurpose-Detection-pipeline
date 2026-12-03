"""CLI:  python -m person_detector --prepare-only | --image photo.jpg [--save out.jpg]"""

import argparse
import json
import logging
import time

import cv2

from . import Config, PersonDetector


def main() -> int:
    ap = argparse.ArgumentParser(prog="person_detector", description=__doc__)
    ap.add_argument("--image", help="image to run detection on")
    ap.add_argument("--save", help="write an annotated copy here")
    ap.add_argument("--prepare-only", action="store_true", help="download/export/build, then exit")
    ap.add_argument("--resolution", type=int, default=Config.resolution)
    ap.add_argument("--conf", type=float, default=Config.confidence)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--workspace-gb", type=int, default=1, help="TensorRT workspace limit in GB (default: 1)")
    args = ap.parse_args()
    if not (args.image or args.prepare_only):
        ap.error("give --image or --prepare-only")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    detector = PersonDetector(Config(
        resolution=args.resolution,
        confidence=args.conf,
        fp16=not args.fp32,
        workspace_gb=args.workspace_gb,
    ))
    if args.prepare_only:
        detector.prepare()
        return 0

    frame = cv2.imread(args.image)
    if frame is None:
        ap.error(f"cannot read image: {args.image}")
    with detector:
        start = time.perf_counter()
        persons = detector.detect(frame)
        latency_ms = (time.perf_counter() - start) * 1000

    print(json.dumps({
        "latency_ms": round(latency_ms, 1),
        "persons": [{"bbox": list(p.bbox), "confidence": round(p.confidence, 4)} for p in persons],
    }, indent=2))
    if args.save:
        for p in persons:
            x1, y1, x2, y2 = p.bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{p.confidence:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imwrite(args.save, frame)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
