# Android Porting Contract — Design Spec

**Date:** 2026-08-15
**Status:** Approved (brainstorming), ready for implementation plan
**Owner:** face_detection recognition core (solo)
**Consumer:** teammate building the Android app

## 1. Problem

The recognition core runs in Python (InsightFace `buffalo_s`: SCRFD detection +
`w600k_mbf.onnx` MobileFaceNet embedder, NumPy gallery). The product target is
**on-device Android** recognition, ported by a different developer. This project
owns the whole vision path but stays in Python and ships a **porting contract**:
model artifacts + an exact spec + golden reference vectors so the Kotlin port can
be verified against the Python bit-for-bit.

The load-bearing risk: the calibrated announce threshold is only valid on the
phone if the phone produces the **same embeddings** we calibrated on. Two things
must be pinned — the embedding model, and the **alignment** (5-point warp to
112×112) feeding it. The contract is therefore a *parity* artifact, not just prose.

## 2. Chosen approach — Golden-vectors contract (Approach A)

- Android runs the **exact same `w600k_mbf.onnx`** via ONNX Runtime Mobile. No
  model conversion, so the embedder cannot drift.
- Deliverable: frozen preprocessing + alignment spec, `reference_vectors` that
  Python emits (input crop → 512-d embedding → match decision), and a parity check
  the teammate runs.
- Rejected: **B (TFLite conversion)** — introduces the very drift we are removing,
  only justified if teammate cannot use ONNX Runtime on Android. **C (prose-only
  spec)** — no way to catch alignment drift, invalidates the measured FAR that is
  this project's whole credibility.

## 3. The seam that carries risk

Phone pipeline: `camera → detect+align → embed → match → announce`.

- **Frozen (ours):** aligned-crop spec (112×112, ArcFace 5-point template +
  similarity warp), embedder (`w600k_mbf.onnx` via ORT Mobile), gallery/threshold
  rules.
- **Teammate's:** camera capture, on-phone detector choice, TTS, UI, lifecycle,
  cooldown timer.
- **Risky seam:** `detect+align`. We use SCRFD on the laptop; the phone will not.
  The design makes this seam *testable* (Stage 3), not assumed.

## 4. Reference package — split golden vectors at the aligned crop

Cutting the reference at the crop boundary makes each stage independently
verifiable:

- **Stage 1 — embedder parity (detector-independent):** `crops/*.png` (aligned
  112×112 via `insightface.utils.face_align.norm_crop`) → `embeddings.json`
  (expected 512-d vector + tolerance). Teammate feeds the same PNGs through ORT
  Mobile and must reproduce each vector. Proves preprocessing + model parity with
  **zero dependence on their detector**.
- **Stage 2 — gallery-logic parity (pure math):** `gallery_cases.json` — a set of
  {stored gallery, query embedding} → expected `{state, score, enrolled}`. Ports
  the two-threshold / provisional rules and verifies them exactly.
- **Stage 3 — alignment parity (empirical, one-time):** teammate exports a few of
  *their* aligned crops from full images; we compare their crop's embedding vs our
  SCRFD-aligned crop's embedding for the same faces. High agreement ⇒ calibrated
  `ANNOUNCE_T` transfers; low ⇒ recalibrate on their alignment. Surfaces silent
  threshold drift instead of shipping it.

## 5. Package layout

```
android_port/
  CONTRACT.md              # the frozen spec (§7)
  models/w600k_mbf.onnx    # copied from ~/.insightface/models/buffalo_s
  export_reference.py      # regenerates reference/ from the Python core
  reference/
    crops/*.png            # Stage-1 aligned inputs
    embeddings.json        # crop -> expected 512-d vector + tolerance
    gallery_cases.json     # Stage-2 gallery+query -> expected decision
  VERIFY.md                # what the teammate runs + pass thresholds
```

## 6. Preprocessing / alignment facts to FREEZE (verify in spike first)

These are the InsightFace ArcFace conventions the contract must state exactly.
**They must be verified against the actual `rec` model config in
`~/.insightface/models/buffalo_s/` before being frozen — do not trust from
memory.**

- Aligned face size: **112×112**.
- ArcFace 5-point reference template (for 112×112):
  ```
  [[38.2946, 51.6963],
   [73.5318, 51.5014],
   [56.0252, 71.7366],
   [41.5493, 92.3655],
   [70.7299, 92.2041]]
  ```
  Landmark order: left eye, right eye, nose tip, left mouth corner, right mouth corner.
- Similarity transform: estimated from the 5 detected landmarks to the template
  (umeyama / `cv2.estimateAffinePartial2D`), then `warpAffine` to 112×112.
- Embedder input: **RGB**, `(pixel − 127.5) / 127.5`, NCHW float32, shape (1,3,112,112).
- Embedder output: 512-d, then **L2-normalize** (matches `embedder.py:31`).
- Cosine similarity = dot product on L2-normalized vectors.

## 7. CONTRACT.md sections

1. Pipeline + boundary (§3).
2. **Alignment spec** — template coords, similarity transform, landmark semantics,
   and how to source the 5 points from the chosen Android detector (e.g. ML Kit
   landmark → ArcFace-point mapping).
3. **Embedder I/O** — the §6 preprocessing; runtime ONNX Runtime Mobile, shipped
   `.onnx`, no conversion.
4. **Gallery/match rules** — cosine = dot; person score = best of their embeddings;
   `ANNOUNCE_T`/`ENROLL_T`; approved→`known`, unapproved→`seen`, none→`unknown`;
   `MAX_EMB`; the `observe()` enroll-on-confident rule.
5. **Thresholds** — calibrated numbers, derivation, explicit note that they are
   alignment-dependent (ties to Stage 3).
6. **Verification protocol** — tolerances (embedding cosine ≥ 0.999 vs golden;
   Stage-2 decisions exact) + the one-time Stage-3 check.

## 8. Testing ladder (what "fully tested" means)

| Level | Proves | Runner | Automatable now |
|-------|--------|--------|-----------------|
| 0 | Python gallery logic is correct | `pytest` | **Yes** |
| 1 | Threshold is calibrated (real FAR) | `collect.py` → `run_calibration.py` | No — webcam + people |
| 2 | Exported reference reproduces Python | `export_reference.py --self-test` | **Yes** |
| 3 | Android port matches golden vectors | teammate, on-device via `VERIFY.md` | No — device |
| 4 | Phone detector agrees with SCRFD (alignment parity) | joint, Stage 3 | No — device |
| 5 | End-to-end on-device acceptance | joint, live | No — device |

Levels **0 and 2** plus the contract docs are the scope of this implementation.
Levels 1, 4, 5 are manual (camera/people/device) and out of scope for automation.

## 9. Scope

**In scope (this plan):**
- Level 0: `pytest` unit tests for `gallery.py` (state machine, two-threshold enroll
  gate, provisional/approved, best-of-embeddings, norm sanity).
- Level 2: `export_reference.py` (emits crops + `embeddings.json` +
  `gallery_cases.json`) with a `--self-test` mode.
- `android_port/CONTRACT.md` and `android_port/VERIFY.md`.
- Copy `w600k_mbf.onnx` into `android_port/models/`.
- A preprocessing-constants spike that verifies §6 against the real model config.

**Out of scope:** TFLite conversion; any Kotlin/Android code; on-device enrollment
UI; the calibration data collection itself (Level 1). Calibration proceeds as a
parallel manual track and is not blocked by this plan.

## 10. Non-goals / YAGNI

- No vector DB / index — gallery is brute-force by design at 20–60 people.
- No new dependencies beyond what the core already uses (InsightFace, numpy,
  opencv, pytest).
- No test framework beyond `pytest`; the reference vectors *are* the port test.
