"""Capture labelled face images from a webcam.

You need your own data. Benchmark datasets are front-facing and well-lit;
a camera on a spectacle frame is not. The gap between those two is the
thing you are going to measure, so capture BOTH conditions:

    python3 collect.py ren --condition portrait   # front-on, good light
    python3 collect.py ren --condition egocentric # phone held at eye level,
                                                  # walking, turning, backlit

Writes to data/<condition>/<name>/*.jpg

SPACE captures, C captures continuously, Q quits.
"""

import argparse
import time
from pathlib import Path
import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--condition", default="portrait")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    d = Path(args.out) / args.condition / args.name
    d.mkdir(parents=True, exist_ok=True)
    n = len(list(d.glob("*.jpg")))

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera {args.camera}")

    burst, last = False, 0.0
    print("SPACE=capture  C=toggle burst  Q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        shot = False
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        elif k == ord("c"):
            burst = not burst
        elif k == ord(" "):
            shot = True

        if burst and time.time() - last > 0.25:
            shot, last = True, time.time()

        if shot:
            cv2.imwrite(str(d / f"{n:04d}.jpg"), frame)
            n += 1

        view = frame.copy()
        cv2.putText(view, f"{args.condition}/{args.name}  n={n}"
                    + ("  [BURST]" if burst else ""),
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("collect", view)

    cap.release()
    cv2.destroyAllWindows()
    print(f"{n} images in {d}")


if __name__ == "__main__":
    main()
