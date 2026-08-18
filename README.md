# memory-aid-core

Recognition core + calibration harness for the SIH dementia memory aid.

This is Phase 1 and 2 of the build plan: the part where the technical risk
actually lives. Everything downstream (Kotlin port, ESP32 frame, caregiver
app) is engineering with a known outcome. This is not.

It is Python and it runs on a laptop with a webcam. **Do not start on Android
until this works** — you want to be porting a system you've already measured,
not debugging recognition and Android at the same time.

---

## Setup

```bash
uv sync
```

Then prefix the scripts below with `uv run` (e.g. `uv run drift_sim.py`).

First run downloads `buffalo_s` (~125 MB) to `~/.insightface/models/`.
It bundles SCRFD detection with `w600k_mbf.onnx` — MobileFaceNet trained on
WebFace600K. That matters: it's the same architecture family you'll deploy
via TFLite, so scores measured here transfer reasonably to the phone.

---

## The pipeline

```
collect.py  ->  run_calibration.py  ->  demo.py
 (get data)      (pick threshold)       (show it)
```

### 1. Collect

```bash
python3 collect.py ren    --condition portrait
python3 collect.py ren    --condition egocentric
python3 collect.py asmit  --condition portrait
python3 collect.py asmit  --condition egocentric
```

Capture **both conditions for every person.** Portrait is front-on, well lit,
face centred. Egocentric is the phone held at eye level while walking and
turning — off-angle, motion blurred, backlit from windows and doorways.

Aim for 8+ images per person per condition, and at least 5 people. Below that
you don't have enough impostor pairs to calibrate against.

### 2. Calibrate

```bash
python3 run_calibration.py data/portrait
python3 run_calibration.py data/egocentric
```

Writes `<condition>_roc.png` and `<condition>_threshold.json`, and prints the
threshold to paste into `ANNOUNCE_T` in `gallery.py`.

**Run both. The gap between them is your contribution** — see below.

### 3. Demo

```bash
python3 demo.py --gallery gallery.json --announce-t 0.6074
```

`E` enrols the largest face (prompts for name + verbatim introduction, as
passive capture would). `A` enrols and approves, standing in for caregiver
seeding. Box colours: green = known, amber = seen-but-unapproved,
red = unknown.

### 4. Drift simulation (no data needed — run it today)

```bash
python3 drift_sim.py
```

Runs on synthetic embeddings, so it works before you've collected anything.

---

## What each file is for

| File | Purpose |
|---|---|
| `embedder.py` | Detect + embed. L2-normalised, largest face first. |
| `gallery.py` | Who we know. Two-threshold matching, provisional enrollment. |
| `calibrate.py` | ROC, threshold at a target FAR. Produces the reliability slide. |
| `drift_sim.py` | Do gallery updates help or poison? Synthetic, runs now. |
| `collect.py` | Webcam capture into `data/<condition>/<person>/`. |
| `run_calibration.py` | Embed a dataset → threshold + ROC plot. |
| `demo.py` | Live recognition loop. |

---

## The two design rules, and why they're in the code

**Two thresholds.** Announcing a name is reversible; writing an embedding
into someone's template is not. So `ENROLL_T` is much stricter than
`ANNOUNCE_T`. Without this, one confident mismatch poisons a template and
the error compounds — gallery drift.

**Provisional by default.** Anyone can claim to be anyone. Passively enrolled
people are `approved=False` until a caregiver confirms them. Until then the
device says *"you have met this person before"* and never asserts a name.
This closes a real elder-impersonation vector for about ten lines of code.

Failure here is asymmetric and the code should reflect that. A false negative
is silence — harmless. A false accept tells a patient a stranger is their son.
Calibrate FAR first, accept whatever recall costs you.

---

## Results so far (synthetic, reproducible)

`drift_sim.py`, 50 people, single-frame enrollment, 40 rounds, mean of 5 seeds:

| Mislabel rate | Policy | Start | End | Δ |
|---|---|---|---|---|
| 0% | none | 84.4% | 85.4% | +1.0% |
| 0% | naive | 86.7% | 92.1% | +5.4% |
| 0% | **two_thr** | 86.6% | **95.8%** | **+9.2%** |
| 5% | none | 81.7% | 82.2% | +0.5% |
| 5% | naive | 82.4% | 86.3% | +3.9% |
| 5% | **two_thr** | 82.6% | **91.1%** | **+8.6%** |
| 15% | none | 74.2% | 72.8% | −1.4% |
| 15% | naive | 73.0% | 77.8% | +4.9% |
| 15% | **two_thr** | 73.3% | **83.8%** | **+10.6%** |

Two things to say about this on stage:

1. Learning from confirmed re-sightings recovers most of what single-frame
   passive enrollment gives up versus manual multi-angle enrollment.
2. The two-threshold policy beats naive appending at every noise level, and
   the gap **widens** as noise increases — which is the drift effect, measured.

This is synthetic. Replace it with real numbers as soon as you have data.
Say "synthetic" out loud when you present it; claiming otherwise is the kind
of thing that unravels badly under questioning.

---

## The number that matters

Everyone at SIH doing face recognition will quote a benchmark figure off a
model card — 99.x% on LFW. That number is misleading for a head-mounted
camera and **you will be able to prove it**, because you'll have the rig.

Run `run_calibration.py` on both conditions and put them side by side:

```
portrait   : FAR 0.1%, recall __%
egocentric : FAR 0.1%, recall __%
```

If recall drops from 97% to 80%, that drop is your finding. It justifies the
hardware decisions, explains the design, and demonstrates you tested your own
system instead of trusting someone else's evaluation. It is worth more than
any accuracy number you could quote.

---

## Week one

- [ ] `uv sync`, confirm the model downloads
- [ ] `python3 drift_sim.py` — you have a slide today
- [ ] Collect 8+ images × 2 conditions × 5+ people (a lab session, one hour)
- [ ] Run calibration on both conditions, save both ROC plots
- [ ] Paste the portrait threshold into `ANNOUNCE_T`
- [ ] Get `demo.py` running for a live enrol-then-recognise loop
- [ ] Time the full loop on the slowest laptop you have — latency is a
      feasibility claim you'll need to defend

**Not yet:** Android, ESP32, bone conduction, caregiver app, TTS, ASR.
Every one of those is a known quantity. This isn't.

---

## Known gaps

- `collect.py` and `demo.py` need a camera and have not been run headless.
  Expect small fixes on first use.
- `ANNOUNCE_T` / `ENROLL_T` in `gallery.py` are placeholders. They are
  **wrong until you run calibration on your own data.**
- Single-face-in-frame is assumed at enrollment. Binding a voice to the
  correct face among several people is an open research problem; stated as
  a v1 limitation rather than solved.
