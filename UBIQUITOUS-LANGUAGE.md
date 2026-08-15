# Ubiquitous Language — Memory Aid Recognition Core

This file is the shared dictionary for the project. When we talk about the
system — in code, in commit messages, on slides, in the caregiver app later —
we use these exact words to mean these exact things. One word, one meaning.
That is what "ubiquitous language" means: the *same language everywhere*.

---

## Part 1 — The project explained like you're five

Imagine glasses with a tiny camera on them. A grandpa who forgets faces wears
them. When his grandson walks up, a little voice in the glasses whispers,
*"This is Rohan, your grandson. He said he'd bring cake."*

That's the whole idea. The hard part is the whispering the **right** name.

- If the glasses stay quiet when they shouldn't → grandpa just doesn't hear a
  name. No harm done. He can ask.
- If the glasses say the **wrong** name — "this is your son" about a
  stranger — that's scary and dangerous. A bad person could trick grandpa.

So the golden rule of this whole project: **it is much better to say nothing
than to say the wrong thing.** We would rather the glasses be shy than be
confidently wrong.

To do its job, the computer turns each face into a list of numbers — like a
secret fingerprint made only of numbers. Two pictures of the *same* person
make *almost-matching* number-fingerprints. Two *different* people make
number-fingerprints that don't match. The computer just checks: "does this new
face's fingerprint match anyone in my address book?"

Right now we're not building the glasses yet. We're doing the **hard, risky
part first** on a laptop with a webcam: proving the face-matching actually
works and measuring exactly how good it is. Once we trust it, *then* we put it
on the glasses.

---

## Part 2 — The Language (glossary)

Every entry has a **plain-words** line (the five-year-old version) and a
**precise** line (what it exactly means in the code). `_Avoid_` lists words we
should *not* use, so we don't confuse ourselves.

### The face-to-numbers part

**Embedding**
Plain: the number-fingerprint of a face.
Precise: a fixed-length list of numbers (a vector) that a neural network
produces from a face image. Same person → similar embeddings; different people
→ dissimilar ones.
_Avoid_: feature, encoding, descriptor, faceprint.

**Embedder**
Plain: the machine that turns a face picture into its number-fingerprint.
Precise: the `Embedder` class in `embedder.py`, wrapping the InsightFace
`buffalo_s` model. It both *finds* faces and *turns them into embeddings*.

**Detection**
Plain: *finding* where a face is in the picture (drawing a box around it).
Precise: the SCRFD stage inside `buffalo_s`. Happens before recognition. A
picture with no findable face is a **detection miss**.
_Avoid_: recognition (that's the next, separate step).

**Recognition**
Plain: deciding *who* the found face belongs to.
Precise: turning the detected face into an embedding (via the MobileFaceNet
`w600k_mbf.onnx` model) and comparing it to the gallery.
_Avoid_: detection, identification.

**L2-normalised**
Plain: every fingerprint is shrunk to the same "size" so they're fair to
compare.
Precise: each embedding is scaled to length 1 (a unit vector). Because of
this, comparing two faces is just one multiply-and-add. Everything downstream
assumes this is already done.
_Avoid_: normalized (spelling aside), scaled, standardised.

**Similarity score**
Plain: a number saying how much two faces look alike. Higher = more alike.
Precise: the cosine similarity between two L2-normalised embeddings, which is
just their dot product. Ranges from about −1 (opposite) to 1 (identical).
_Avoid_: distance, confidence, probability. (It is *not* a probability.)

### The address book part

**Gallery**
Plain: the address book of people the glasses know.
Precise: the `Gallery` in `gallery.py`. Holds every known Person and does the
matching. Small on purpose (tens of people), so matching is brute-force.
_Avoid_: database, index, registry.

**Person**
Plain: one entry in the address book.
Precise: the `Person` record — an id, a name, the verbatim intro text, an
approved flag, and up to five embeddings of their face.
_Avoid_: user, contact, identity, profile.

**Template**
Plain: all the face-fingerprints we've saved for one person.
Precise: the list of embeddings stored on a Person. Matching compares a new
face against a person's *best* template embedding.
_Avoid_: model (overloaded), profile.

**Intro text**
Plain: the exact words a person said when they introduced themselves.
Precise: a string stored verbatim on a Person and never parsed. Read back when
announcing a known person.
_Avoid_: bio, description, notes.

### The "adding someone" part

**Enrollment**
Plain: adding a new face to the address book.
Precise: saving a person + embedding into the gallery. Two flavours below.
_Avoid_: registration, signup.

**Passive enrollment**
Plain: the glasses quietly notice a new person on their own.
Precise: enrolling from a single sighting, with no caregiver involved. The
person starts **provisional** (see below).
_Avoid_: auto-enroll, background enroll.

**Caregiver seeding**
Plain: a trusted grown-up (the caregiver) adds a person and vouches for them.
Precise: enrolling *and* approving in one step — an approved Person from the
start. In today's `demo.py` this is the `A` key.
_Avoid_: admin add, manual enroll.

**Re-sighting**
Plain: seeing someone we already know, again.
Precise: a later observation of an already-enrolled person. If the match is
very strong, it may be added to their template to sharpen it over time.
_Avoid_: re-detection, revisit.

### The "how sure are we" part — the heart of the project

**Threshold**
Plain: the "sure enough" line. Score above the line → we act; below → we don't.
Precise: a similarity-score cutoff. This project deliberately uses **two**
different thresholds (below), not one.
_Avoid_: cutoff, limit (in prose; "threshold" only).

**Announce threshold** (`ANNOUNCE_T`)
Plain: how sure we must be before *saying a name out loud*.
Precise: the looser threshold. If the best match scores above it, we may
announce. Saying a name is reversible, so this can be lower.
_Avoid_: match threshold, recognition threshold.

**Enroll threshold** (`ENROLL_T`)
Plain: how sure we must be before *writing a new face into someone's template*.
Precise: the much stricter threshold. Only re-sightings above it get saved.
Writing into a template is *not* reversible, so this must be high.
_Avoid_: update threshold, save threshold.

**Two-threshold policy**
Plain: it's easy to say a name, but hard to change the address book.
Precise: the core design rule — announce loosely, enroll strictly — that stops
one confident mistake from corrupting a person's template. `drift_sim.py`
exists to measure that this policy beats the naive one.
_Avoid_: dual threshold, tiered matching.

**Provisional**
Plain: "I think I've met this person, but nobody trustworthy has confirmed
their name."
Precise: a Person with `approved = False`. The system will acknowledge them but
will **never say their name**.
_Avoid_: pending, unverified, temporary.

**Approved**
Plain: a caregiver has confirmed this person really is who they say.
Precise: a Person with `approved = True`. Only these are safe to announce by
name.
_Avoid_: verified, confirmed, trusted.

**Match state**
Plain: the three possible answers when a face shows up.
Precise: the result of `Gallery.match`, exactly one of:
- **known** — matched an *approved* person → safe to say their name + intro.
- **seen** — matched a *provisional* person → say "you've met them before,"
  but no name.
- **unknown** — matched nobody above the announce threshold → maybe enroll.
_Avoid_: match/no-match, hit/miss, recognized/unrecognized.

**Cooldown**
Plain: after saying someone's name, wait a while before saying it again.
Precise: a per-person timer (`COOLDOWN`, 30s) so the glasses don't repeat
themselves every single frame. A product choice, not an optimisation.
_Avoid_: debounce, throttle, rate limit.

### The "how good is it, really" part — calibration

**Calibration**
Plain: measuring how good the matching is, and *choosing* the "sure enough"
line on purpose instead of guessing.
Precise: the process in `calibrate.py` / `run_calibration.py` that picks the
announce threshold from real data and produces the reliability plot.
_Avoid_: tuning, training (no training happens), evaluation.

**Genuine pair**
Plain: two pictures that really are the same person.
Precise: a pair of embeddings with the same label; their similarity should be
high.
_Avoid_: positive pair, match pair.

**Impostor pair**
Plain: two pictures of two different people.
Precise: a pair of embeddings with different labels; their similarity should be
low.
_Avoid_: negative pair, mismatch pair.

**False accept**
Plain: the scary mistake — saying a stranger *is* someone they're not.
Precise: an impostor pair scoring above the threshold. The dangerous error
this whole design fights against.
_Avoid_: false positive (use "false accept" — it names the real-world harm).

**False negative**
Plain: the harmless mistake — not recognising someone we actually know.
Precise: a genuine pair scoring below the threshold. Costs us silence, nothing
worse.
_Avoid_: miss, false reject (pick one — we use "false negative").

**FAR — False Accept Rate**
Plain: out of all the stranger-pairs, how often would we wrongly say a name?
Precise: the fraction of impostor pairs scoring above the threshold. We choose
a **target FAR** (e.g. 0.1%) *first* and accept whatever recall results.
_Avoid_: FPR, error rate.

**Recall**
Plain: out of all the people we *should* recognise, how many did we?
Precise: the fraction of genuine pairs scoring above the threshold (also called
true-positive rate / TPR). We report it; we do **not** optimise it at FAR's
expense.
_Avoid_: sensitivity, hit rate, accuracy.

**Operating point**
Plain: the exact spot we chose to stand at — this much safety for this much
recall.
Precise: the (FAR, recall) pair produced by our chosen threshold. The single
dot on the ROC curve.
_Avoid_: sweet spot, setting.

**ROC curve / AUC**
Plain: a picture showing the trade-off between the scary mistake and the
harmless one, across every possible "sure enough" line.
Precise: false-accept-rate vs recall as the threshold sweeps. AUC (area under
curve) is a single 0–1 summary of how separable the two are.
_Avoid_: PR curve, accuracy plot.

### The two test conditions — our actual finding

**Portrait condition**
Plain: nice photos — front-on, good light, face centred.
Precise: the easy dataset (`data/portrait/`). Recognition should do well here.
This is roughly what everyone else's benchmark numbers assume.
_Avoid_: frontal, studio, clean.

**Egocentric condition**
Plain: real glasses-camera photos — off to the side, blurry, backlit, walking.
Precise: the hard dataset (`data/egocentric/`). Recognition drops here.
_Avoid_: in-the-wild, first-person, POV.

**The gap**
Plain: how much worse the glasses-view is than the nice photos.
Precise: the drop in recall (at the same FAR) from portrait to egocentric. This
number is the project's actual contribution — nobody else measuring off a model
card has it.

### Drift — the thing we're afraid of

**Gallery drift** (a.k.a. **poisoning**)
Plain: the address book slowly going bad because we saved wrong faces into it.
Precise: template corruption from adding mismatched embeddings during
re-sightings; errors compound over time. The two-threshold policy is the
defence.
_Avoid_: decay, rot, corruption (use "drift" or "poisoning").

**Mislabel rate**
Plain: how often, in a test, a face is secretly the wrong person.
Precise: in `drift_sim.py`, the probability a simulated sighting actually
belongs to someone else — the noise we test drift-resistance against.
_Avoid_: error rate, noise level.

**Update policy**
Plain: the rule for whether we save a re-sighting into someone's template.
Precise: one of `none` (never save), `naive` (save anything above announce),
or `two_thr` (save only above enroll). `drift_sim.py` compares all three.
_Avoid_: strategy, mode.

---

## Part 3 — What we have to do next

We're in the **prove-it-on-a-laptop** phase. Do **not** start on Android,
ESP32, bone-conduction audio, or the caregiver app yet — those are known
engineering. The risk lives here. In order:

1. **Install and confirm the model downloads.**
   `uv sync`, then run anything that imports the embedder so `buffalo_s`
   (~125 MB) downloads. ✅ once it runs without error.

2. **Get the free win today — run the drift simulation.**
   `uv run drift_sim.py`. Needs no camera and no data. It produces the
   `two_thr`-beats-`naive` table — that's a presentable result immediately.

3. **Collect real data — both conditions, every person.**
   For 5+ people, capture 8+ images each in **both** portrait and egocentric:
   `uv run collect.py <name> --condition portrait` and again with
   `--condition egocentric`. Below ~5 people there aren't enough impostor
   pairs to calibrate honestly.

4. **Calibrate both conditions and save both plots.**
   `uv run run_calibration.py data/portrait` and again for
   `data/egocentric`. Each writes a `_roc.png` and a `_threshold.json`.

5. **Record the gap.** Put portrait recall and egocentric recall side by side
   at the same FAR. That drop is the finding — write it down.

6. **Wire in the real threshold.** Paste the portrait threshold printed by
   calibration into `ANNOUNCE_T` in `gallery.py` (it's a placeholder until you
   do). Note `ENROLL_T` should stay much stricter.

7. **Run the live demo end-to-end.**
   `uv run demo.py --gallery gallery.json --announce-t <your number>`.
   Enrol someone (`E` provisional, `A` approved), then walk up and confirm the
   right **match state** and name come out, with the cooldown working.

8. **Time the full loop on the slowest laptop you have.** Latency is a
   feasibility claim you'll have to defend — measure it now.

**Known gaps to keep honest about:** the thresholds are placeholders until
step 6; all current numbers are **synthetic** until step 4 gives real ones
(say "synthetic" out loud when presenting); and binding a voice to the right
face when several people are in frame is an unsolved v1 limitation, not a
solved problem.
