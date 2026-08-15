"""Live recognition loop -- the thing you actually show people.

    python3 demo.py --gallery gallery.json

E enrolls the largest face in frame (asks for name + introduction on the
terminal, exactly as passive capture would capture it). A enrolls-and-approves,
standing in for the caregiver seeding step.

Announcements respect a per-person cooldown. A device that narrates every
frame gets left in a drawer -- the cooldown is a product decision, not an
optimisation.
"""

import argparse
import time
from pathlib import Path
import cv2

from embedder import Embedder
from gallery import Gallery

COOLDOWN = 30.0   # seconds before re-announcing the same person

COLOUR = {"known": (0, 200, 0), "seen": (0, 190, 220), "unknown": (60, 60, 220)}


def announce(state, person, score):
    if state == "known":
        line = f"{person.name}."
        if person.intro_text:
            line += f' They said: "{person.intro_text}"'
        if person.seen_count > 1:
            line += f" Seen {person.seen_count} times."
    elif state == "seen":
        line = "You have met this person before, but I cannot confirm who."
    else:
        return
    print(f"[{state} {score:.3f}] {line}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gallery", default="gallery.json")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--announce-t", type=float, default=None)
    args = ap.parse_args()

    kw = {} if args.announce_t is None else {"announce_t": args.announce_t}
    g = (Gallery.load(args.gallery, **kw) if Path(args.gallery).exists()
         else Gallery(**kw))
    print(f"gallery: {len(g.people)} people, announce_t={g.announce_t:.3f}")

    emb = Embedder()
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"could not open camera {args.camera}")

    last_said = {}
    print("E=enrol  A=enrol+approve  Q=quit")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = emb.embed(frame)

        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break

        if k in (ord("e"), ord("a")) and faces:
            name = input("name: ").strip()
            intro = input("introduction (verbatim): ").strip()
            pid = f"{name.lower().replace(' ', '_')}_{int(time.time())}"
            g.add(pid, name, faces[0][0], intro_text=intro,
                  approved=(k == ord("a")))
            g.save(args.gallery)
            print(f"enrolled {name} "
                  f"({'approved' if k == ord('a') else 'provisional'})")

        for v, box, _ in faces:
            state, person, score, _ = g.observe(v)
            label = person.name if (person and state == "known") else state

            now = time.time()
            if person and now - last_said.get(person.pid, 0) > COOLDOWN:
                announce(state, person, score)
                last_said[person.pid] = now

            x1, y1, x2, y2 = box
            c = COLOUR[state]
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            cv2.putText(frame, f"{label} {score:.2f}", (x1, max(y1 - 8, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, c, 2)

        cv2.imshow("memory aid", frame)

    g.save(args.gallery)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
