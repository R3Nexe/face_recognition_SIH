# Android Port Verification Runbook

This document describes the three verification stages for the Android port of the recognition core. The port is correct if and only if it reproduces the numbers and decisions pinned in `CONTRACT.md`. **All three stages must pass before shipping.**

---

## Quick Reference

| Stage | Scope | Depends On | Automatable | When to Run |
|-------|-------|-----------|-------------|------------|
| **1** | Embedder preprocessing + model | `reference/crops/`, `reference/embeddings.json` | Yes (Android-side) | First, before Stage 2 |
| **2** | Gallery match/observe rules | `reference/gallery_cases.json` | Yes (Android-side) | After Stage 1 passes |
| **3** | Alignment detector parity | Real device, ~5 own-aligned crops | No (joint owner + teammate) | After Stages 1–2 pass, before shipping |

---

## Stage 1: Embedder Parity

**Goal:** prove that the Android embedding pipeline (preprocessing + ONNX model + L2-norm) produces the same 512-d vectors as the Python reference.

**Prerequisites:**
- `android_port/models/w600k_mbf.onnx` is copied to your Android project.
- `android_port/reference/crops/` — aligned 112×112 PNG images from the Python pipeline (see README.md, "Owner-Side Manual Steps" Step 1, for how the Python owner generates these).
- `android_port/reference/embeddings.json` — expected 512-d L2-normalized embedding vectors and metadata.

**Setup (Android-side):**

1. Load `w600k_mbf.onnx` via ONNX Runtime Mobile (the exact file, unchanged — no conversion or quantization).
2. For each PNG in `reference/crops/`:
   - Read as BGR image.
   - **Preprocess per CONTRACT.md §3:**
     - Convert BGR → RGB (OpenCV reads BGR by default).
     - Map pixels: `(px − 127.5) / 127.5` → float32 in range `[-1, 1]`.
     - Reshape to NCHW: `(1, 3, 112, 112)`.
   - Run the ONNX model; extract the raw 512-d output.
   - **L2-normalize:** `v /= (norm(v) + 1e-10)`.
   - Load the expected embedding from `embeddings.json`.
   - Compute cosine similarity: `score = android_emb · expected_emb` (dot product).
   - **Assert `score ≥ 0.999`** (per `CONTRACT.md §6`, `TOLERANCE_COS = 0.999`).

3. Report: number of crops tested, number passed, any failures with their filenames.

**What this proves:**
- Preprocessing is byte-exact (RGB conversion, scaling, tensor layout).
- Model and weights loaded correctly.
- L2-normalization is correct.
- Cosine similarity is computed correctly as a dot product of normalized vectors.

**Typical pass rate:** 1.0 (all crops) if preprocessing and model-loading are correct. Any score `< 0.999` indicates a bug in preprocessing or model loading.

---

## Stage 2: Gallery-Logic Parity

**Goal:** prove that the Android gallery match/observe implementation is bit-compatible with the Python `gallery.py` logic.

**Prerequisites:**
- `android_port/reference/gallery_cases.json` — a set of synthetic test cases, each describing a gallery, a query embedding, and the expected result.
- Your Android port of `gallery.py` (match/observe functions, two-threshold rules, provisional/approved logic).

**Setup (Android-side):**

For each case in `gallery_cases.json`:

1. **Build the gallery:** instantiate a Gallery with `ANNOUNCE_T = 0.6074`, `ENROLL_T = 0.6137`, `MAX_EMB = 5`.
2. **Load people:** for each person in the case's `"gallery"` array, add them with their stored embeddings:
   - `gallery.add(pid, name, embeddings[0], approved)`.
   - Append any remaining embeddings to that person's template.
3. **Query:** call your `gallery.observe(query_embedding)` and capture:
   - `state` — one of `"unknown"`, `"seen"`, or `"known"` (as enums or strings).
   - `person` — the matched person, or `null` if `state == "unknown"`.
   - `score` — the best cosine similarity between the query and the gallery.
   - `enrolled` — boolean: was the query embedding appended to the matched person's template?
4. **Assert:**
   - `state == expected["state"]` (exact match, case-sensitive).
   - `enrolled == expected["enrolled"]` (exact boolean).
   - `abs(score - expected["score"]) < 1e-4` (float dot product should agree well beyond float32 precision if ported correctly).

5. Report: number of cases tested, number passed, any failures with the case index and the mismatch details.

**What this proves:**
- `match()` — correct best-of-template logic, two-threshold rules, match-state computation.
- `observe()` — correct enroll-on-confident gate and state tracking.
- No implicit approval logic tied to score or frequency.
- `MAX_EMB` cap is respected.

**Typical pass rate:** 1.0 if the gallery logic is ported correctly. A `state` mismatch or score drift > 1e-4 indicates a logic bug.

---

## Stage 3: Alignment Parity (Joint, One-Time)

**Goal:** prove that the Android detector's landmarks, when mapped onto the ArcFace template and aligned, produce embeddings similar to the Python SCRFD-aligned crops. This is the empirical check that the calibrated `ANNOUNCE_T` transfers to the Android detector before trusting it in production.

**Prerequisites (Android-side):**
- Face detector + landmark extraction (e.g., ML Kit Face Detection) wired up.
- Landmark points mapped to ArcFace semantic labels per CONTRACT.md §2.
- Alignment (similarity warp via `estimateAffinePartial2D` or equivalent) producing 112×112 crops.
- ONNX model + preprocessing + L2-norm from Stage 1.

**Prerequisites (Python owner-side):**
- Real calibrated `ANNOUNCE_T` (from `run_calibration.py` on real data; see README.md, "Owner-Side Manual Steps" Step 2).
- ~5 reference face photos (can be the same photos used for calibration, or new ones).

**Procedure (joint):**

1. **Android teammate:**
   - Select ~5 face photos (same source images or new ones; must have faces the Android detector can find).
   - Run the Android detector + landmark mapper + alignment pipeline on each.
   - Export the resulting 112×112 aligned crops (e.g., as PNG files or pass them to the embedding model).
   - Embed each crop via the Android ONNX pipeline (stage 1 process).
   - Send the embeddings to the Python owner (5 × 512-d float vectors).

2. **Python owner:**
   - For each of the ~5 photos, run the Python SCRFD detection + `norm_crop` alignment.
   - Embed via InsightFace's `get_feat` and L2-normalize.
   - Compare each Android-aligned embedding against the corresponding SCRFD-aligned embedding for the **same face**:
     - Compute cosine similarity: `sim = android_emb · scrfd_emb`.
     - Expect `sim` well above `ANNOUNCE_T` (e.g., > 0.95 is good; < 0.85 is suspicious).

3. **Interpretation:**
   - **High agreement** (`cosine > 0.95` for all 5 faces): the Android detector's landmarks are close enough to SCRFD's; the calibrated `ANNOUNCE_T = 0.6074` (or whatever was most recently measured) should hold. Safe to ship.
   - **Low agreement** (`cosine < 0.85` for one or more faces): the Android detector's landmarks differ meaningfully from SCRFD's, changing the alignment enough to shift the embedding distribution. Before shipping, recalibrate `ANNOUNCE_T` on the Android alignment (i.e., collect real data on the phone, run calibration against the phone's own aligned crops, and measure the new FAR). Update `CONTRACT.md §5` and `gallery.py:ANNOUNCE_T` with the new threshold.

**What this proves:**
- The Android detector's landmark positions (or their semantic interpretation) match SCRFD's closely enough that alignment is not a source of hidden drift.
- The calibrated threshold transfers to the phone's detector, or identifies whether recalibration is needed.

**Typical timeline:** Stage 3 is run once, late in development (after the Android detector is integrated and tested). It is not a per-build regression test.

---

## Checklist for Shipping

Before releasing the Android build to production:

- [ ] **Stage 1 passes:** all crops achieve cosine ≥ 0.999 vs. reference embeddings.
- [ ] **Stage 2 passes:** all gallery cases produce exact `state`/`enrolled` and `score` within 1e-4.
- [ ] **Stage 3 passes:** ~5 cross-aligned embeddings achieve cosine > 0.95 vs. SCRFD, or recalibration is done and `ANNOUNCE_T` is updated in both `gallery.py` and `CONTRACT.md §5`.
- [ ] The calibrated `ANNOUNCE_T` in the Android app matches what is documented in `CONTRACT.md §5`.
- [ ] FAR/recall numbers and any caveats about the detector/alignment choice are logged or communicated to the care team.

---

## Debugging Hints

### Stage 1 failures (embedder)
- **Score < 0.999:** Check preprocessing (RGB conversion, scaling to `[-1, 1]`, tensor shape NCHW). Compare your intermediate tensors against the Python `embedder.py:embed_one` logic. Make sure L2-norm is applied *after* the model output, not before.
- **Model fails to load:** Ensure the ONNX file is copied exactly (`w600k_mbf.onnx` from `android_port/models/`). ONNX Runtime Mobile may require specific provider setup (e.g., CPU execution provider on Android).

### Stage 2 failures (gallery)
- **State mismatch:** Check the `match()` logic: is `ANNOUNCE_T` being compared correctly? Is `approved` logic correct (return `"known"` only if `approved == true`)?
- **Enrolled mismatch:** Check the `observe()` gate: are you appending only if `score >= ENROLL_T` **and** `len(embeddings) < MAX_EMB`?
- **Score drift > 1e-4:** Float precision should not cause this; check your dot-product implementation. If using a different math library (e.g., BLAS), ensure it gives the same result as a reference implementation on the test vectors.

### Stage 3 failures (alignment)
- **Cosine < 0.85 consistently:** The Android detector's landmark positions differ from SCRFD's. This is not necessarily a bug — SCRFD and ML Kit Face Detection make different anatomical choices. The fix is recalibration on the phone's alignment before shipping. See `run_calibration.py` for the real-data pipeline.
- **One or two crops fail, others pass:** May be detector inconsistency (large faces, extreme angles, partial occlusion). If edge-case failures are rare and high-angle faces are rare in your use case, this is acceptable; document it. If systematic, investigate the landmark mapping (§2 of CONTRACT.md).

---

## Reference Files

- `CONTRACT.md` — full specification. Read §2 (alignment), §3 (embedder I/O), §4 (gallery rules), §5 (thresholds), §6 (stages).
- `android_port/models/w600k_mbf.onnx` — the embedding model, unchanged.
- `android_port/reference/crops/` — aligned reference crops (generated by the Python owner via `export_reference.py`).
- `android_port/reference/embeddings.json` — expected vectors for Stage 1.
- `android_port/reference/gallery_cases.json` — synthetic test cases for Stage 2.
