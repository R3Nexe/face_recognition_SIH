# Android Porting Contract

Frozen spec for porting the recognition core (`embedder.py` + `gallery.py`) to
Kotlin/Android. This is a **parity contract**, not a design suggestion: the
teammate's port is correct if and only if it reproduces the numbers and
decisions this document pins, verified against the golden reference package
in `android_port/reference/` (see §6, Verification protocol).

Background reading before porting: `UBIQUITOUS-LANGUAGE.md` (glossary —
embedding, gallery, template, match state, FAR) and root `CLAUDE.md`
(pipeline overview, the two load-bearing design rules).

---

## 1. Pipeline + boundary

Full on-phone pipeline: `camera → detect+align → embed → match → announce`.

**Frozen (this project owns, ships unchanged):**
- The aligned-crop spec: 112×112, ArcFace 5-point template + similarity warp
  (§2 below).
- The embedder: `w600k_mbf.onnx`, run via ONNX Runtime Mobile, no conversion
  (§3 below).
- Gallery/match rules: two-threshold enroll gate, provisional/approved match
  states (§4 below).

**Teammate's (Android app owns):**
- Camera capture.
- On-phone face detector choice (e.g. ML Kit Face Detection) and its 5
  landmark points, mapped onto the ArcFace template (§2).
- TTS/announcement, UI, app lifecycle, per-person cooldown timer.

**The risky seam is `detect+align`.** The Python reference pipeline detects
faces with SCRFD (bundled in InsightFace `buffalo_s`); the phone will use a
different detector (e.g. ML Kit). Different detectors give slightly different
landmark positions, which changes the aligned crop, which changes the
embedding, which can shift the calibrated `ANNOUNCE_T` off its measured FAR.
This is not assumed safe — it is checked empirically by the Stage-3 parity
step in §6. Everything else in this contract (embedder weights, gallery math)
is either shipped as a frozen artifact or pure math with no room to drift.

---

## 2. Alignment spec

**Aligned face size:** 112×112 pixels.

**ArcFace 5-point reference template** (target coordinates in the 112×112
aligned crop):

```
[[38.2946, 51.6963],   # left eye
 [73.5318, 51.5014],   # right eye
 [56.0252, 71.7366],   # nose tip
 [41.5493, 92.3655],   # left mouth corner
 [70.7299, 92.2041]]   # right mouth corner
```

Landmark order is fixed: **left eye, right eye, nose tip, left mouth corner,
right mouth corner.** "Left"/"right" are the *subject's* left/right (i.e.
left eye appears on the right side of a front-facing image), matching
InsightFace's `insightface.utils.face_align` convention.

**Similarity transform:** estimate a similarity (scale + rotation +
translation, no shear) transform from the 5 detected landmarks to the 5
template points above — `umeyama` in the reference implementation
(`insightface.utils.face_align.norm_crop`), equivalent to OpenCV's
`cv2.estimateAffinePartial2D`. Apply the resulting 2×3 matrix with
`warpAffine` to produce the 112×112 aligned crop. Do not use a full
(non-similarity) affine or perspective warp — that would distort face
geometry the model wasn't trained on.

**Sourcing the 5 points from the Android detector:** the phone's detector
must supply (or let you derive) these five semantic points, not an arbitrary
landmark set. For **ML Kit Face Detection** (`FaceLandmark`), the mapping is:

| ArcFace point | ML Kit `FaceLandmark` type |
|---|---|
| left eye | `LEFT_EYE` |
| right eye | `RIGHT_EYE` |
| nose tip | `NOSE_BASE` |
| left mouth corner | `MOUTH_LEFT` |
| right mouth corner | `MOUTH_RIGHT` |

Confirm ML Kit's "left"/"right" convention matches the subject's-left
convention above before wiring this up (mirror front-camera preview
coordinates if needed) — a swapped left/right pair will silently produce a
plausible-looking but wrong warp and degrade match scores without an obvious
crash. This exact question is what Stage 3 (§6) is designed to catch.

---

## 3. Embedder I/O

**Verified against the real model** on 2026-08-15 via
`android_port/verify_constants.py`, which loads `buffalo_s` and inspects
`app.models["recognition"]` directly (not from memory/docs). Output:

```
input_size : (112, 112)
input_mean : 127.5
input_std  : 127.5
output_shape: [1, 512]
```

These match the standard InsightFace ArcFace convention exactly — no
discrepancy found.

- **Input:** 112×112 RGB image (aligned crop from §2), NCHW float32 tensor,
  shape `(1, 3, 112, 112)`.
- **Preprocessing:** `(pixel − 127.5) / 127.5` per channel (maps `[0,255]` →
  `[-1, 1]`). Confirm color order is RGB, not BGR — OpenCV crops are BGR by
  default and must be channel-swapped before feeding the model (the Python
  reference does this inside InsightFace's `get_feat`).
- **Output:** raw 512-d float vector, then **L2-normalized to unit length**
  (matches `embedder.py:31`, `v /= np.linalg.norm(v) + 1e-10`). All
  downstream comparisons (§4) assume the embedding is already unit-length —
  do not skip this step on Android.
- **Runtime:** ONNX Runtime Mobile. Ship `w600k_mbf.onnx`
  (`android_port/models/w600k_mbf.onnx`, copied verbatim from
  `~/.insightface/models/buffalo_s/w600k_mbf.onnx`) **unchanged** — no TFLite
  conversion, no quantization, no graph optimization pass that could alter
  outputs. This is what makes the embedder itself immune to port drift; only
  the alignment feeding it (§2) is at risk.

---

## 4. Gallery / match rules

Source of truth: `gallery.py`. Port this logic exactly — it is small, pure
math, and fully covered by Stage-2 golden cases (§6).

- **Similarity = dot product.** Because every stored and query embedding is
  L2-normalized (§3), cosine similarity between two embeddings is just their
  dot product: `score = a · b`. No separate norm/cosine step needed.
- **A person's score is the best of their embeddings** (their "template").
  A `Person` can hold up to `MAX_EMB` embeddings; when scoring, compute the
  dot product against every stored embedding for that person and keep the
  max: `gallery.py:90-96` (`best[pid] = max over their embeddings`).
- **Two thresholds**, both calibrated on egocentric data but preliminary (see §5):
  - `ANNOUNCE_T = 0.6074` — the score a match must clear to be reported at all.
  - `ENROLL_T = 0.6137` — the (stricter) score a match must clear before
    the *query* embedding itself gets appended to that person's template.
- **Match states** — the result of matching a query embedding against the
  gallery, exactly one of:
  - **`known`** — best-scoring person is `approved == true` and score ≥
    `ANNOUNCE_T` → safe to announce name + intro text.
  - **`seen`** — best-scoring person is `approved == false` (provisional) and
    score ≥ `ANNOUNCE_T` → acknowledge ("you've met them before") but
    **never** say a name.
  - **`unknown`** — no person scores ≥ `ANNOUNCE_T` (including an empty
    gallery) → caller should offer to enroll.
  This is `Gallery.match` (`gallery.py:74-101`). It is a pure function of the
  gallery contents and the query embedding — no state mutation.
- **`MAX_EMB = 5`** — the cap on embeddings kept per person. Once a person
  has 5 stored embeddings, no more are appended even on a very confident
  re-sighting (`gallery.py:117`, `len(p.embeddings) < MAX_EMB`).
- **`observe()` enroll-on-confident rule** — the full per-sighting flow
  (`gallery.py:103-121`), used at runtime (not `match()` alone):
  1. Run `match()` to get `(state, person, score)`.
  2. If a person matched, bump `last_seen` and `seen_count`.
  3. **Enroll** (append the *query* embedding to that person's template)
     **iff `score >= ENROLL_T` AND `len(person.embeddings) < MAX_EMB`.**
     This is deliberately much stricter than the announce gate — announcing
     a name is reversible, writing into someone's template is not. This is
     what prevents gallery drift (one confident mismatch poisoning a
     template and compounding); see `drift_sim.py` for the experiment that
     measures `two_thr` beating naive single-threshold append.
  4. Return `(state, person, score, enrolled: bool)`.
- **Approval is a separate, explicit action** (`Gallery.approve(pid)`,
  `gallery.py:59-60`) — never set implicitly by a high match score or repeat
  sightings. A person only becomes `approved` via caregiver action in the
  app. Do not add any code path that flips `approved` to `true` based on
  score or frequency — that would reopen the impersonation vector the
  provisional-by-default design closes.

---

## 5. Thresholds

```
ANNOUNCE_T = 0.6074   # calibrated: egocentric, 0.1% target FAR (preliminary)
ENROLL_T   = 0.6137   # calibrated: egocentric, 0.001% target FAR (stricter gate)
```

**These are calibrated, but preliminary — not final ship values.** They came
from `run_calibration.py` on an `egocentric` dataset (5 people, 417 genuine /
1728 impostor pairs), with the threshold set at the `1 − target_far` quantile
of the *impostor* score distribution (see `calibrate.py`). `ANNOUNCE_T` sits at
a 0.1% target FAR (achieved 0.116%); `ENROLL_T` at a 100× stricter 0.001%
target — though with only 1728 impostor pairs, FAR below ~0.06% can't actually
be resolved, so `ENROLL_T` currently lands **at the most-confusable observed
impostor pair**, giving only a ~0.006 margin over `ANNOUNCE_T`. That gap will
widen with more/harder data. **Treat these as a working operating point, not a
guaranteed safety number** — port the *logic* and match Stage-2 golden cases
(§6) against them, but re-run calibration as the dataset grows before treating
either as final.

**Thresholds are alignment-dependent.** A cosine similarity of `0.6074` means
something specific only relative to the alignment pipeline that produced the
embeddings it was calibrated against. If the Android detector's landmarks
(§2) differ from SCRFD's — different jaw crop, different eye localization
precision — the *distribution* of genuine and impostor scores can shift, and
a threshold calibrated on SCRFD-aligned Python crops may not hold on the
phone's own alignment. This is exactly why Stage 3 (§6) exists: it is the
one-time empirical check that the calibrated threshold actually transfers
before it's trusted in production. **Do not ship a final `ANNOUNCE_T` on
Android without running Stage 3 against the phone's actual detector** — this is
the joint check to do together on-device before the thresholds are trusted.

---

## 6. Verification protocol

Golden reference package lives in `android_port/reference/`, generated from
the Python core by `android_port/export_reference.py` (Stage 1) and
`android_port/export_gallery_cases.py` (Stage 2). The port is not "done" —
it is verifiable — only once all three stages pass.

**Stage 1 — embedder parity (detector-independent).**
- Input: `android_port/reference/crops/*.png` — already-aligned 112×112 crops
  produced by the Python pipeline's SCRFD detection + `norm_crop` (so this
  stage has zero dependence on which detector the Android app ends up using).
- Expected output: `android_port/reference/embeddings.json` — for each crop,
  the expected 512-d L2-normalized embedding vector and a tolerance.
- Pass criterion: feed each PNG through the Android ORT Mobile pipeline
  (preprocessing from §3 exactly), take the cosine similarity between the
  Android output and the expected vector, and require **cosine ≥ 0.999** for
  every crop (`TOLERANCE_COS = 0.999` in `export_reference.py`). This proves
  preprocessing + model parity in isolation from alignment/detector choice.

**Stage 2 — gallery-logic parity (pure math, no model needed).**
- Input/expected: `android_port/reference/gallery_cases.json` — a set of
  `{stored gallery (people + embeddings), query embedding} → expected
  {state, score, enrolled}` cases generated directly from `Gallery.observe`
  (`export_gallery_cases.py`), covering `known`/`seen`/`unknown`, best-of-
  embeddings, and the enroll gate.
- Pass criterion: port `gallery.py`'s logic (§4) to Kotlin, run every case,
  and require an **exact match** on `state` and `enrolled` (booleans/enums,
  no tolerance) and the `score` to match to the same rounding used in the
  fixture (float dot product — should agree well beyond float32 precision if
  the math is ported correctly). Any mismatch means the gallery logic itself
  was ported wrong, independent of the model.

**Stage 3 — alignment parity (empirical, one-time, needed before trusting
thresholds in production).**
- The teammate exports a handful of *their own* aligned crops — same source
  photos, run through the Android detector + landmark mapping (§2) instead of
  SCRFD — and embeds them with the same `w600k_mbf.onnx`.
- Compare each Android-aligned embedding against the corresponding
  SCRFD-aligned embedding for the *same face* (from Stage 1's reference set
  or freshly exported via `export_reference.py`).
- High agreement (cosine similarity between the two alignments' embeddings,
  well above `ANNOUNCE_T`) ⇒ the calibrated threshold transfers to the
  phone's detector as-is.
- Low agreement ⇒ the Android detector's landmarks disagree enough with
  SCRFD's that alignment is meaningfully different; recalibrate `ANNOUNCE_T`
  (and re-verify FAR) using the phone's own alignment pipeline before
  shipping, rather than trusting the Python-calibrated number.
- This stage is what turns "we hope the port works" into "we checked" for
  the one part of the pipeline (`detect+align`) that isn't a frozen,
  bit-identical artifact.

Stages 1 and 2 are automatable and detector-independent — they should be run
first and must pass before attempting Stage 3. Stage 3 requires a real
device/detector and is a one-time gate before trusting `ANNOUNCE_T` in
production, not a per-build regression test.
