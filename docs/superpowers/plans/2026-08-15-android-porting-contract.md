# Android Porting Contract Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the porting-contract package (`android_port/`) that lets a teammate's Kotlin Android app reproduce this Python face-recognition core bit-for-bit.

**Architecture:** Freeze the embedder (`w600k_mbf.onnx` run as-is via ONNX Runtime Mobile) and the gallery rules; ship golden reference vectors split at the aligned-crop boundary so embedder parity (Stage 1) and gallery-logic parity (Stage 2) are independently verifiable, with a one-time alignment-parity check (Stage 3) done on-device. Automate everything that doesn't need the real model or real photos; leave model/photo/device steps as clearly-marked manual runs.

**Tech Stack:** Python 3.13, uv, numpy, opencv-python, insightface (`buffalo_s`), pytest.

**Spec:** `docs/superpowers/specs/2026-08-15-android-porting-contract-design.md`

## Global Constraints

- Dependencies via **uv** only (`pyproject.toml` + `uv.lock`); no pip, no `requirements.txt`.
- Python **>= 3.13**.
- All embeddings are **L2-normalized**; cosine similarity = dot product. Never introduce an un-normalized vector into gallery or scoring paths.
- Aligned face size **112×112**; ArcFace 5-point template order = left eye, right eye, nose tip, left mouth corner, right mouth corner.
- Embedder preprocessing (to document in CONTRACT, verify in Task 6): **RGB**, `(pixel − 127.5) / 127.5`, NCHW float32, shape (1,3,112,112); output 512-d then L2-normalize.
- Gallery constants live in `gallery.py`: `ANNOUNCE_T` (placeholder 0.42), `ENROLL_T` (0.62), `MAX_EMB` (5). `ANNOUNCE_T` is uncalibrated — do not hardcode it as "correct" anywhere.
- Use `rtk` prefix for git/shell commands per repo CLAUDE.md.
- Gallery is brute-force by design (20–60 people); no index / vector DB.

---

### Task 1: Add pytest and the Level-0 gallery characterization tests

Locks in that the documented gallery state machine actually behaves as the design claims. `gallery.py` already exists and is believed correct, so these are **characterization tests**: they should pass on first run. If any fails, that is a real bug in the core — stop and investigate, do not edit the test to match.

**Files:**
- Modify: `pyproject.toml` (add pytest dev dependency)
- Create: `tests/__init__.py` (empty)
- Test: `tests/test_gallery.py`

**Interfaces:**
- Consumes: `gallery.Gallery(announce_t, enroll_t)`, `Gallery.add(pid, name, embedding, intro_text="", approved=False)`, `Gallery.match(embedding) -> (state, person, score)`, `Gallery.observe(embedding, now=None) -> (state, person, score, enrolled)`, `gallery.MAX_EMB`.
- Produces: nothing consumed by later tasks (pure verification).

- [ ] **Step 1: Add pytest as a dev dependency**

Run: `rtk uv add --dev pytest`
Expected: `pyproject.toml` gains a dev-dependency group with pytest; `uv.lock` updates.

- [ ] **Step 2: Create the empty test package marker**

Create `tests/__init__.py` with no content.

- [ ] **Step 3: Write the failing tests**

Create `tests/test_gallery.py`:

```python
import numpy as np
import pytest

from gallery import Gallery, MAX_EMB


def unit(i, dim=8):
    """Deterministic i-th standard basis vector (already L2-normalized)."""
    v = np.zeros(dim, dtype=np.float32)
    v[i] = 1.0
    return v


def test_empty_gallery_is_unknown():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    state, person, score = g.match(unit(0))
    assert state == "unknown"
    assert person is None
    assert score == 0.0


def test_approved_match_is_known():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    state, person, score = g.match(unit(0))
    assert state == "known"
    assert person.name == "Alice"
    assert score == pytest.approx(1.0)


def test_unapproved_match_is_seen_never_named():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Bob", unit(0), approved=False)
    state, person, score = g.match(unit(0))
    assert state == "seen"
    assert person.pid == "p1"  # matched, but caller must not announce the name


def test_orthogonal_query_is_unknown():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    state, person, score = g.match(unit(1))
    assert state == "unknown"
    assert score == pytest.approx(0.0)


def test_observe_does_not_enroll_below_enroll_t():
    # score lands between announce_t and enroll_t: matched, not enrolled.
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # a query at cos = 0.5 with the stored vector
    q = np.array([0.5, np.sqrt(0.75), 0, 0, 0, 0, 0, 0], dtype=np.float32)
    state, person, score, enrolled = g.observe(q)
    assert score == pytest.approx(0.5, abs=1e-4)
    assert enrolled is False
    assert len(person.embeddings) == 1


def test_observe_enrolls_when_confident():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # exact match, score 1.0 >= enroll_t -> appends the query embedding
    state, person, score, enrolled = g.observe(unit(0))
    assert enrolled is True
    assert len(person.embeddings) == 2


def test_observe_stops_enrolling_at_max_emb():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    # starts at 1 embedding; confident observes append until MAX_EMB reached
    for _ in range(MAX_EMB + 3):
        g.observe(unit(0))
    assert len(g.people["p1"].embeddings) == MAX_EMB


def test_person_score_is_best_of_their_embeddings():
    g = Gallery(announce_t=0.42, enroll_t=0.62)
    g.add("p1", "Alice", unit(0), approved=True)
    g.people["p1"].embeddings.append(unit(1).tolist())
    g._dirty = True
    # query aligned with the second embedding -> best score wins
    state, person, score = g.match(unit(1))
    assert state == "known"
    assert score == pytest.approx(1.0)
```

- [ ] **Step 4: Run the tests**

Run: `rtk uv run pytest tests/test_gallery.py -v`
Expected: all 8 PASS (characterization of existing correct behavior). If a test FAILS, stop — a core invariant is broken; report it rather than editing the test.

- [ ] **Step 5: Commit**

```bash
rtk uv run pytest tests/test_gallery.py -q && \
rtk git add pyproject.toml uv.lock tests/__init__.py tests/test_gallery.py && \
rtk git commit -m "test: characterization tests for gallery state machine

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 2: Stage-2 gallery-cases export with self-test

Emits `gallery_cases.json` — the golden Stage-2 vectors the Kotlin port checks its gallery logic against. Pure math, synthetic embeddings, no model or photos. The Python `Gallery` is the source of truth; the self-test guards against nondeterminism and export bugs.

**Files:**
- Create: `android_port/__init__.py` (empty)
- Create: `android_port/export_gallery_cases.py`
- Test: `tests/test_export_gallery_cases.py`

**Interfaces:**
- Consumes: `gallery.Gallery`, `gallery.ANNOUNCE_T`, `gallery.ENROLL_T`, `gallery.MAX_EMB`.
- Produces: `export_gallery_cases.build_cases(seed: int = 0) -> dict` and `export_gallery_cases.write_cases(out_path: str, seed: int = 0) -> dict`; JSON schema `{announce_t, enroll_t, max_emb, dim, cases: [{gallery: [{pid,name,approved,embeddings:[[float]]}], query: [float], expected: {state, score, enrolled}}]}`.

- [ ] **Step 1: Create the package marker**

Create `android_port/__init__.py` with no content.

- [ ] **Step 2: Write the failing test**

Create `tests/test_export_gallery_cases.py`:

```python
import json
import numpy as np

from android_port.export_gallery_cases import build_cases, write_cases


def test_build_cases_is_deterministic():
    a = build_cases(seed=0)
    b = build_cases(seed=0)
    assert a == b


def test_cases_cover_all_three_states():
    doc = build_cases(seed=0)
    states = {c["expected"]["state"] for c in doc["cases"]}
    assert states == {"known", "seen", "unknown"}


def test_every_stored_embedding_is_unit_norm():
    doc = build_cases(seed=0)
    for c in doc["cases"]:
        for person in c["gallery"]:
            for e in person["embeddings"]:
                assert abs(np.linalg.norm(e) - 1.0) < 1e-5


def test_expected_matches_gallery_engine(tmp_path):
    # Reload the written file and re-run the real Gallery: expected must reproduce.
    from gallery import Gallery
    out = tmp_path / "gallery_cases.json"
    write_cases(str(out), seed=0)
    doc = json.loads(out.read_text())
    for c in doc["cases"]:
        g = Gallery(announce_t=doc["announce_t"], enroll_t=doc["enroll_t"])
        for person in c["gallery"]:
            first, *rest = person["embeddings"]
            g.add(person["pid"], person["name"], np.asarray(first, dtype=np.float32),
                  approved=person["approved"])
            for e in rest:
                g.people[person["pid"]].embeddings.append(e)
            g._dirty = True
        state, ppl, score, enrolled = g.observe(np.asarray(c["query"], dtype=np.float32))
        assert state == c["expected"]["state"]
        assert score == c["expected"]["score"]
        assert enrolled == c["expected"]["enrolled"]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `rtk uv run pytest tests/test_export_gallery_cases.py -v`
Expected: FAIL with `ModuleNotFoundError: android_port.export_gallery_cases`.

- [ ] **Step 4: Write minimal implementation**

Create `android_port/export_gallery_cases.py`:

```python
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
        g = Gallery(announce_t=ANNOUNCE_T, enroll_t=ENROLL_T)
        stored = []
        for pid, name, approved, embs in gallery_people:
            g.add(pid, name, embs[0], approved=approved)
            for e in embs[1:]:
                g.people[pid].embeddings.append(e.tolist())
            g._dirty = True
            stored.append({"pid": pid, "name": name, "approved": approved,
                           "embeddings": [_round(e) for e in embs]})
        state, ppl, score, enrolled = g.observe(query)
        cases.append({
            "gallery": stored,
            "query": _round(query),
            "expected": {"state": state, "score": round(float(score), 6),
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `rtk uv run pytest tests/test_export_gallery_cases.py -v`
Expected: all 4 PASS.

- [ ] **Step 6: Generate the reference file and run the CLI self-test**

Run:
```bash
rtk uv run python android_port/export_gallery_cases.py && \
rtk uv run python android_port/export_gallery_cases.py --self-test
```
Expected: writes `android_port/reference/gallery_cases.json`; prints `self-test OK: 5 cases, states=['known', 'seen', 'unknown']`.

- [ ] **Step 7: Commit**

```bash
rtk git add android_port/__init__.py android_port/export_gallery_cases.py \
  tests/test_export_gallery_cases.py android_port/reference/gallery_cases.json && \
rtk git commit -m "feat: Stage-2 gallery-cases golden vectors + self-test

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 3: Stage-1 crop→embedding export — pure core (fake embedder)

The Stage-1 exporter with the InsightFace dependency injected behind a small protocol, so the pure logic (largest-face selection loop, JSON schema, L2-norm assertion, PNG writing) is fully unit-testable without the model or photos.

**Files:**
- Create: `android_port/export_reference.py`
- Test: `tests/test_export_reference.py`

**Interfaces:**
- Consumes: nothing from prior tasks.
- Produces:
  - Protocol `CropEmbedder` with `align_crop(bgr_image) -> np.ndarray | None` (112×112×3 uint8 BGR) and `embed_crop(crop_bgr) -> np.ndarray` (512-d L2-normalized).
  - `export_reference.export(embedder: CropEmbedder, images: list[tuple[str, np.ndarray]], out_dir: str) -> dict` returning `{model, dim, tolerance_cos, items: [{crop, label, embedding: [float]}]}` and writing `crops/<label>.png` + `embeddings.json`.
  - Task 4 supplies the real `CropEmbedder` and wires `main()`.

- [ ] **Step 1: Write the failing test**

Create `tests/test_export_reference.py`:

```python
import json
import hashlib
import numpy as np
import cv2

from android_port.export_reference import export


class FakeEmbedder:
    """Deterministic stand-in: crop is a fixed pattern, embedding hashes the label."""
    def align_crop(self, bgr_image):
        if bgr_image is None or bgr_image.size == 0:
            return None
        return (np.arange(112 * 112 * 3, dtype=np.uint8).reshape(112, 112, 3))

    def embed_crop(self, crop):
        h = int(hashlib.sha256(crop.tobytes()).hexdigest(), 16)
        rng = np.random.default_rng(h % (2**32))
        v = rng.standard_normal(512).astype(np.float32)
        return v / np.linalg.norm(v)


def _img():
    return np.full((200, 200, 3), 127, dtype=np.uint8)


def test_export_writes_crops_and_embeddings(tmp_path):
    doc = export(FakeEmbedder(), [("alice", _img()), ("bob", _img())], str(tmp_path))
    assert len(doc["items"]) == 2
    for item in doc["items"]:
        assert (tmp_path / item["crop"]).exists()
        assert len(item["embedding"]) == 512
        assert abs(np.linalg.norm(item["embedding"]) - 1.0) < 1e-5


def test_export_skips_images_with_no_face(tmp_path):
    class NoFace(FakeEmbedder):
        def align_crop(self, bgr_image):
            return None
    doc = export(NoFace(), [("ghost", _img())], str(tmp_path))
    assert doc["items"] == []


def test_saved_crop_reproduces_embedding(tmp_path):
    # The core promise: reload the PNG, embed again, get the same vector.
    emb = FakeEmbedder()
    doc = export(emb, [("alice", _img())], str(tmp_path))
    item = doc["items"][0]
    reloaded = cv2.imread(str(tmp_path / item["crop"]))
    again = emb.embed_crop(reloaded)
    assert np.allclose(again, item["embedding"], atol=1e-6)


def test_embeddings_json_schema(tmp_path):
    export(FakeEmbedder(), [("alice", _img())], str(tmp_path))
    doc = json.loads((tmp_path / "embeddings.json").read_text())
    assert set(doc) >= {"model", "dim", "tolerance_cos", "items"}
    assert doc["dim"] == 512
```

- [ ] **Step 2: Run test to verify it fails**

Run: `rtk uv run pytest tests/test_export_reference.py -v`
Expected: FAIL with `ImportError`/`ModuleNotFoundError` for `android_port.export_reference`.

- [ ] **Step 3: Write minimal implementation (pure core only)**

Create `android_port/export_reference.py`:

```python
"""Stage-1 golden vectors: aligned crop -> 512-d embedding.

The InsightFace dependency is injected as a CropEmbedder so the export logic
is testable without the model. Task 4 wires the real InsightFace-backed
implementation and the CLI.

    python android_port/export_reference.py <images_dir> [--out android_port/reference]
"""

import json
from pathlib import Path
from typing import Protocol

import numpy as np
import cv2

MODEL = "w600k_mbf.onnx"
DIM = 512
TOLERANCE_COS = 0.999


class CropEmbedder(Protocol):
    def align_crop(self, bgr_image: np.ndarray) -> np.ndarray | None: ...
    def embed_crop(self, crop_bgr: np.ndarray) -> np.ndarray: ...


def export(embedder: CropEmbedder, images, out_dir: str) -> dict:
    """images: iterable of (label, bgr_image). Writes crops/<label>.png +
    embeddings.json under out_dir. Returns the JSON document."""
    out = Path(out_dir)
    (out / "crops").mkdir(parents=True, exist_ok=True)
    items = []
    for label, img in images:
        crop = embedder.align_crop(img)
        if crop is None:
            continue
        rel = f"crops/{label}.png"
        cv2.imwrite(str(out / rel), crop)
        # embed the SAVED crop so the pair is self-consistent after round-trip
        saved = cv2.imread(str(out / rel))
        emb = embedder.embed_crop(saved)
        emb = np.asarray(emb, dtype=np.float32).flatten()
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        items.append({"crop": rel, "label": label,
                      "embedding": [round(float(x), 6) for x in emb]})
    doc = {"model": MODEL, "dim": DIM, "tolerance_cos": TOLERANCE_COS, "items": items}
    (out / "embeddings.json").write_text(json.dumps(doc, indent=2))
    return doc
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `rtk uv run pytest tests/test_export_reference.py -v`
Expected: all 4 PASS.

- [ ] **Step 5: Commit**

```bash
rtk git add android_port/export_reference.py tests/test_export_reference.py && \
rtk git commit -m "feat: Stage-1 crop/embedding export core (injected embedder)

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 4: Wire the real InsightFace CropEmbedder + CLI

Adds the real `CropEmbedder` (SCRFD detect → largest face → `norm_crop` → recognition model) and the `main()` CLI to `export_reference.py`. This code path imports InsightFace and needs the model; its unit test only checks CLI argument wiring with a fake. **The real export run (against your photos) is a manual step recorded in Task 7 — an automated agent should not attempt to download/run the model.**

**Files:**
- Modify: `android_port/export_reference.py`
- Test: `tests/test_export_reference_cli.py`

**Interfaces:**
- Consumes: `export_reference.export`, `embedder.Embedder` (for the `FaceAnalysis` app), `insightface.utils.face_align.norm_crop`.
- Produces: `export_reference.InsightFaceCropEmbedder` (implements `CropEmbedder`), `export_reference.load_images(dir) -> list[tuple[str, np.ndarray]]`, `export_reference.main()`.

- [ ] **Step 1: Write the failing test (CLI + image loader, no model)**

Create `tests/test_export_reference_cli.py`:

```python
import numpy as np
import cv2

from android_port import export_reference as er


def test_load_images_reads_jpg_and_png(tmp_path):
    cv2.imwrite(str(tmp_path / "a.jpg"), np.full((10, 10, 3), 5, np.uint8))
    cv2.imwrite(str(tmp_path / "b.png"), np.full((10, 10, 3), 9, np.uint8))
    (tmp_path / "notes.txt").write_text("ignore me")
    imgs = er.load_images(str(tmp_path))
    labels = sorted(label for label, _ in imgs)
    assert labels == ["a", "b"]
    assert all(isinstance(im, np.ndarray) for _, im in imgs)


def test_main_uses_export_with_a_real_looking_embedder(tmp_path, monkeypatch):
    # Prove main() wires load_images -> export without importing the model.
    cv2.imwrite(str(tmp_path / "x.jpg"), np.full((10, 10, 3), 5, np.uint8))
    captured = {}

    class FakeER:
        def align_crop(self, img):
            return np.zeros((112, 112, 3), np.uint8)
        def embed_crop(self, crop):
            return np.ones(512, np.float32)

    monkeypatch.setattr(er, "InsightFaceCropEmbedder", lambda: FakeER())
    monkeypatch.setattr("sys.argv", ["export_reference.py", str(tmp_path),
                                     "--out", str(tmp_path / "ref")])
    er.main()
    assert (tmp_path / "ref" / "embeddings.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `rtk uv run pytest tests/test_export_reference_cli.py -v`
Expected: FAIL — `load_images` / `InsightFaceCropEmbedder` / `main` not defined.

- [ ] **Step 3: Implement the real embedder + CLI**

Append to `android_port/export_reference.py`:

```python
import argparse


def load_images(images_dir: str):
    paths = sorted(Path(images_dir).glob("*.jpg")) + sorted(Path(images_dir).glob("*.png"))
    out = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is not None:
            out.append((p.stem, img))
    return out


class InsightFaceCropEmbedder:
    """Real CropEmbedder: SCRFD detect -> largest face -> ArcFace norm_crop ->
    w600k_mbf recognition model. Alignment matches the Python core exactly."""
    def __init__(self, model="buffalo_s", det_size=640):
        from insightface.app import FaceAnalysis
        self.app = FaceAnalysis(name=model, providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(det_size, det_size))
        self.rec = self.app.models["recognition"]

    def align_crop(self, bgr_image):
        from insightface.utils import face_align
        faces = self.app.get(bgr_image)
        if not faces:
            return None
        f = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return face_align.norm_crop(bgr_image, landmark=f.kps, image_size=112)

    def embed_crop(self, crop_bgr):
        feat = self.rec.get_feat(crop_bgr)
        return np.asarray(feat, dtype=np.float32).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images_dir", help="folder of face .jpg/.png (one face each)")
    ap.add_argument("--out", default="android_port/reference")
    args = ap.parse_args()
    embedder = InsightFaceCropEmbedder()
    imgs = load_images(args.images_dir)
    doc = export(embedder, imgs, args.out)
    print(f"wrote {len(doc['items'])}/{len(imgs)} crops+embeddings to {args.out}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `rtk uv run pytest tests/test_export_reference_cli.py -v`
Expected: both PASS (no model import — `InsightFaceCropEmbedder` is monkeypatched).

- [ ] **Step 5: Run the whole automated suite**

Run: `rtk uv run pytest -q`
Expected: all tests from Tasks 1–4 PASS.

- [ ] **Step 6: Commit**

```bash
rtk git add android_port/export_reference.py tests/test_export_reference_cli.py && \
rtk git commit -m "feat: real InsightFace CropEmbedder + export CLI

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 5: Copy the model artifact into the package

Ships the exact embedder the Android side must run via ONNX Runtime Mobile.

**Files:**
- Create: `android_port/models/w600k_mbf.onnx` (copied)
- Create: `android_port/models/README.md`

- [ ] **Step 1: Copy the ONNX model**

Run:
```bash
mkdir -p android_port/models && \
cp ~/.insightface/models/buffalo_s/w600k_mbf.onnx android_port/models/w600k_mbf.onnx && \
rtk ls android_port/models
```
Expected: `w600k_mbf.onnx` (~13 MB) present.

- [ ] **Step 2: Record provenance**

Create `android_port/models/README.md`:

```markdown
# Model artifact

- `w600k_mbf.onnx` — the recognition (embedding) model from InsightFace
  `buffalo_s`, copied verbatim from `~/.insightface/models/buffalo_s/`.
- Input: 112×112×3 RGB, `(px − 127.5) / 127.5`, NCHW float32, shape (1,3,112,112).
- Output: 512-d embedding; **L2-normalize before use** (cosine = dot product).
- Android runs this file **unchanged** via ONNX Runtime Mobile. Do not convert.
- Detection/alignment (SCRFD `det_500m.onnx`) is NOT shipped — the phone owns
  detect+align and must reproduce the ArcFace 5-point alignment (see CONTRACT.md).
```

- [ ] **Step 3: Commit**

```bash
rtk git add android_port/models/w600k_mbf.onnx android_port/models/README.md && \
rtk git commit -m "chore: ship w600k_mbf.onnx embedder artifact for the port

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 6: Verify preprocessing constants against the real model (spike) and write CONTRACT.md

Confirms the frozen preprocessing numbers instead of trusting them from memory, then writes the contract. **Needs the local model** — run by the human or an agent with the model available; if the model can't be loaded, record the standard InsightFace values and flag them "unverified" rather than inventing numbers.

**Files:**
- Create: `android_port/verify_constants.py`
- Create: `android_port/CONTRACT.md`

- [ ] **Step 1: Write the constants probe**

Create `android_port/verify_constants.py`:

```python
"""Print the recognition model's actual preprocessing constants.

    python android_port/verify_constants.py
"""
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=-1, det_size=(640, 640))
rec = app.models["recognition"]
print("input_size :", rec.input_size)
print("input_mean :", rec.input_mean)
print("input_std  :", rec.input_std)
print("output_shape:", rec.output_shape)
```

- [ ] **Step 2: Run the probe and record the output**

Run: `rtk uv run python android_port/verify_constants.py`
Expected (InsightFace ArcFace convention): `input_size (112, 112)`, `input_mean 127.5`, `input_std 127.5`, `output_shape [., 512]`. Note the actual printed values to paste into CONTRACT.md §3. If any value differs from the spec, use the printed value and note the discrepancy.

- [ ] **Step 3: Write CONTRACT.md**

Create `android_port/CONTRACT.md` covering the six sections from the spec (§7): pipeline+boundary; alignment spec (template coords, similarity transform via `estimateAffinePartial2D`, landmark semantics, ML Kit→ArcFace point mapping guidance); embedder I/O (the **verified** constants from Step 2); gallery/match rules (cosine=dot, best-of-embeddings, `ANNOUNCE_T`/`ENROLL_T`, approved→known / unapproved→seen / none→unknown, `MAX_EMB`, `observe()` enroll gate); thresholds (state current `ANNOUNCE_T=0.42` as **placeholder/uncalibrated**, note alignment-dependence and the Stage-3 requirement); verification protocol (embedding cosine ≥ 0.999 vs golden, Stage-2 decisions exact, plus one-time Stage-3 alignment parity). Include the exact ArcFace 5-point template from the spec §6.

- [ ] **Step 4: Commit**

```bash
rtk git add android_port/verify_constants.py android_port/CONTRACT.md && \
rtk git commit -m "docs: CONTRACT.md + constants probe for the Android port

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

### Task 7: Write VERIFY.md (teammate's runbook) and the manual-steps note

The teammate-facing runbook for Stages 1–3, plus a short note recording the manual owner-side steps that automation can't do.

**Files:**
- Create: `android_port/VERIFY.md`
- Create: `android_port/README.md`

- [ ] **Step 1: Write VERIFY.md**

Create `android_port/VERIFY.md` describing, for the Android developer:
- **Stage 1:** load each `reference/crops/*.png`, run `models/w600k_mbf.onnx` via ONNX Runtime Mobile with the CONTRACT §3 preprocessing, L2-normalize, and assert cosine ≥ `tolerance_cos` (0.999) vs the matching vector in `reference/embeddings.json`.
- **Stage 2:** for each case in `reference/gallery_cases.json`, build the gallery, run the query through the ported match/observe logic, and assert `state`, `score` (abs tol 1e-4), and `enrolled` match `expected`.
- **Stage 3 (joint, one-time):** export ~5 of the app's own aligned crops from real photos; the Python owner embeds the same faces via SCRFD alignment; compare embeddings (cosine) and confirm the calibrated `ANNOUNCE_T` still separates. If agreement is low, recalibrate on the app's alignment before shipping.

- [ ] **Step 2: Write the package README + manual-steps note**

Create `android_port/README.md` summarizing the package layout and listing the **owner-side manual steps** not covered by automation:
1. Run `export_reference.py <photos_dir>` with real face photos to generate `reference/crops/` + `reference/embeddings.json` (needs the model).
2. Run the real calibration (`collect.py` → `run_calibration.py`) and paste the calibrated `ANNOUNCE_T` into `gallery.py` and CONTRACT.md §5.
3. Do Stage-3 alignment parity with the teammate once the app has a detector.

- [ ] **Step 3: Commit**

```bash
rtk git add android_port/VERIFY.md android_port/README.md && \
rtk git commit -m "docs: VERIFY.md runbook + owner manual-steps note

Claude-Session: https://claude.ai/code/session_0134Sdqrw5caTx8mjssQgKDN"
```

---

## Notes for the executor

- Tasks 1–5 are fully automatable (Task 5 needs the local model file, which is present at `~/.insightface/models/buffalo_s/`).
- Task 6 Step 2 and the Task 7 README manual steps need the real model / real photos / a device; do not fake their outputs.
- After all tasks: `rtk uv run pytest -q` must be green. The reference files (`gallery_cases.json`, and — after the manual run — `embeddings.json` + crops) plus CONTRACT.md/VERIFY.md are the deliverable handed to the teammate.
