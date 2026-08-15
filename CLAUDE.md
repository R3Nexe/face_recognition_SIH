# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Recognition core + calibration harness for a head-mounted "memory aid" (SIH
dementia project). This is the Python risk-reduction phase: get face
recognition measured and de-risked on a laptop+webcam **before** any Android /
ESP32 port. The design and constants here are meant to transfer to a later
TFLite/MobileFaceNet deployment, so `embedder.py` deliberately uses the same
architecture family (InsightFace `buffalo_s` → SCRFD + `w600k_mbf.onnx`).

See `UBIQUITOUS-LANGUAGE.md` for the project glossary — use those exact terms
(embedding, gallery, template, provisional/approved, match state, FAR, drift,
portrait/egocentric) consistently in code, comments, and commits.

## Commands

Dependencies are managed with **uv** (`pyproject.toml` + `uv.lock`). There is
no `requirements.txt` and no pip workflow. Requires Python >= 3.13.

```bash
uv sync                                   # install deps into .venv
uv run drift_sim.py                       # synthetic drift experiment, needs no data/model
uv run collect.py <name> --condition portrait|egocentric   # webcam capture -> data/<condition>/<name>/*.jpg
uv run run_calibration.py data/portrait   # embed dataset -> <stem>_roc.png + <stem>_threshold.json
uv run run_calibration.py data/egocentric --far 0.001
uv run demo.py --gallery gallery.json --announce-t 0.42     # live recognition loop
```

First run of anything that imports `embedder.py` downloads `buffalo_s`
(~125 MB) to `~/.insightface/models/`. `collect.py` and `demo.py` need a
camera and an interactive OpenCV window (SPACE/C/Q and E/A/Q keys
respectively); they cannot run headless. `drift_sim.py` and — given a `data/`
folder of images — `run_calibration.py` are the only things runnable without a
webcam.

There is **no test suite and no linter config**. Don't invent commands for them.

## Pipeline

`collect.py` (gather labelled images) → `run_calibration.py` (choose the
announce threshold at a target FAR, emit ROC) → hand-copy the printed
threshold into `ANNOUNCE_T` → `demo.py` (live enrol-and-recognise). The
threshold is transferred by editing source, not read from the JSON at runtime —
`run_calibration.py` prints the number to paste into `gallery.py:ANNOUNCE_T`.

## Architecture and the invariants that span files

Everything routes through **L2-normalised embeddings**, so cosine similarity is
a plain dot product. `Embedder.embed` returns faces **largest-first** (on a
head-mounted camera the person being addressed is the biggest face). This
normalisation is assumed everywhere downstream — `calibrate.score_pairs` and
`Gallery.match` both treat `X @ X.T` / `mat @ v` as cosine similarity. Don't
add an un-normalised embedding into either path.

Three load-bearing design rules, each realised in code — preserve them:

1. **Two thresholds (`gallery.py`).** `ANNOUNCE_T` (say a name) is far looser
   than `ENROLL_T` (write a new embedding into someone's template).
   Announcing is reversible; poisoning a template is not. `Gallery.observe`
   only appends a sighting when `score >= ENROLL_T` (and `len < MAX_EMB`).
   This is what prevents gallery drift, and `drift_sim.py` is the experiment
   that measures it (`two_thr` policy beats `naive` append at every noise level).

2. **Provisional by default (`gallery.py`).** `Person.approved` starts `False`.
   `Gallery.match` returns state `"known"` (safe to announce name + intro) only
   for approved people; unapproved matches return `"seen"` (acknowledge, never
   name); no match returns `"unknown"`. This closes an elder-impersonation
   vector — never make the code assert a name for an unapproved person.

3. **Asymmetric failure — fix FAR first.** A false negative is silence
   (harmless); a false accept tells a patient a stranger is their relative.
   `calibrate.calibrate` therefore sets the threshold at the
   `1 - target_far` quantile of the *impostor* distribution and reports
   whatever recall that costs — recall is never optimised at FAR's expense.

The core comparison between "portrait" and "egocentric" conditions is the
project's actual deliverable: the recall drop between them (run
`run_calibration.py` on both) is the finding, not the absolute accuracy number.

`ANNOUNCE_T`/`ENROLL_T` in `gallery.py` are **placeholders** and wrong until
calibrated on real data. The `drift_sim.py` results and any quoted numbers are
**synthetic** — keep that label attached to them.

## Files

- `embedder.py` — `Embedder` wrapping InsightFace; `embed` (all faces,
  largest-first) and `embed_one` (largest only, enrollment).
- `gallery.py` — `Person` dataclass + `Gallery` (brute-force dot-product
  matching, JSON persist, two-threshold `observe`). Holds the tunable constants.
- `calibrate.py` — `score_pairs` / `calibrate` / `roc` / `report`; the
  FAR-first threshold selection and ROC/histogram plot.
- `run_calibration.py` — CLI: embed a `data/<condition>/` tree → threshold JSON + ROC.
- `collect.py` — webcam capture CLI.
- `demo.py` — live recognition loop with per-person announce `COOLDOWN` (30s).
- `drift_sim.py` — synthetic update-policy experiment (`none`/`naive`/`two_thr`).
