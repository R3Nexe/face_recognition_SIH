"""Emit Stage-2 golden gallery-logic vectors for the Android port.

Synthetic unit-vector embeddings only -- this exercises the two-threshold /
provisional gallery rules, which are dimension-agnostic. The real 512-d
embeddings live in Stage-1 (export_reference.py). The Python Gallery is the
source of truth; expected values are whatever it produces.

    python android_port/export_gallery_cases.py            # write reference/gallery_cases.json
    python android_port/export_gallery_cases.py --self-test
"""

import argparse
import json
from pathlib import Path

import numpy as np

from gallery import Gallery, ANNOUNCE_T, ENROLL_T, MAX_EMB

DIM = 8


def _unit(rng):
    v = rng.standard_normal(DIM).astype(np.float32)
    v /= np.linalg.norm(v) + 1e-10
    return v


def _round(v):
    return [round(float(x), 6) for x in v]


def _blend(a, b, cos, rng):
    """A unit vector whose dot with unit `a` is approximately `cos`."""
    # component along a, plus orthogonal filler from b
    perp = b - np.dot(b, a) * a
    perp /= np.linalg.norm(perp) + 1e-10
    v = cos * a + np.sqrt(max(0.0, 1.0 - cos * cos)) * perp
    return (v / (np.linalg.norm(v) + 1e-10)).astype(np.float32)


def build_cases(seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cases = []

    def record(gallery_people, query):
        # Round all embeddings and query to 6 dp FIRST
        rounded_embeddings = {}
        for pid, name, approved, embs in gallery_people:
            rounded_embeddings[(pid, name, approved)] = [_round(e) for e in embs]

        rounded_query = _round(query)

        # Build gallery with rounded embeddings
        g = Gallery(announce_t=ANNOUNCE_T, enroll_t=ENROLL_T)
        stored = []
        for pid, name, approved, embs in gallery_people:
            rounded_embs = rounded_embeddings[(pid, name, approved)]
            # Add first embedding
            g.add(pid, name, np.asarray(rounded_embs[0], dtype=np.float32), approved=approved)
            # Add remaining embeddings
            for e in rounded_embs[1:]:
                g.people[pid].embeddings.append(e)
            g._dirty = True
            stored.append({"pid": pid, "name": name, "approved": approved,
                           "embeddings": rounded_embs})

        # Run observe on rounded query
        state, ppl, score, enrolled = g.observe(np.asarray(rounded_query, dtype=np.float32))

        # Store expected with score at FULL precision (not rounded)
        cases.append({
            "gallery": stored,
            "query": rounded_query,
            "expected": {"state": state, "score": float(score),
                         "enrolled": bool(enrolled)},
        })

    a, b = _unit(rng), _unit(rng)

    # known: approved person, exact match (score 1.0 -> also enrolls)
    record([("p1", "Alice", True, [a.copy()])], a.copy())
    # seen: unapproved person, exact match
    record([("p2", "Bob", False, [a.copy()])], a.copy())
    # unknown: query orthogonal to the only person
    record([("p1", "Alice", True, [a.copy()])], b.copy())
    # matched but below enroll_t: cos 0.5 with an approved person
    record([("p1", "Alice", True, [a.copy()])], _blend(a, b, 0.5, rng))
    # best-of-embeddings: query matches the 2nd stored template
    record([("p1", "Alice", True, [a.copy(), b.copy()])], b.copy())

    return {"announce_t": ANNOUNCE_T, "enroll_t": ENROLL_T, "max_emb": MAX_EMB,
            "dim": DIM, "cases": cases}


def write_cases(out_path: str, seed: int = 0) -> dict:
    doc = build_cases(seed=seed)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, indent=2))
    return doc


def _self_test():
    a = build_cases(seed=0)
    b = build_cases(seed=0)
    assert a == b, "build_cases is not deterministic"
    states = {c["expected"]["state"] for c in a["cases"]}
    assert states == {"known", "seen", "unknown"}, f"missing states: {states}"
    print(f"self-test OK: {len(a['cases'])} cases, states={sorted(states)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="android_port/reference/gallery_cases.json")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    write_cases(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
