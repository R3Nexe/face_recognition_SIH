# INTEGRATION.md — Face Recognition → BLIND Assistant

**For:** the BLIND Assistant integrator (the person wiring my part into the
main system, then relaying the Android contract onward).
**What you're receiving:** a self-contained **face *recognition*** module —
"*who* is this person," with a caregiver-approval and anti-impersonation model
built in. It is **not** a face *detector* in the YOLO sense and **not** a
safety component.

Read this once before touching the code. It maps my module onto the stack in
`blind_assist.md` and flags the two or three things that will bite you if you
skip them.

---

## 1. Where this fits in your architecture

Your `blind_assist.md §31` splits the system into three lanes:

```
FAST / DETERMINISTIC        SLOW / INTELLIGENT         INDEPENDENT SAFETY
   C++ Vision                   Python                     Rust
   (YOLO, TTC, occupancy)       (RAG, LLM, agents)         (heartbeat, safety)
```

**Face recognition belongs in the SLOW / INTELLIGENT (Python) lane.** It is
CPU-bound (~tens to low-hundreds of ms per frame), and nothing about "is this
my son?" is on the collision-avoidance critical path.

> ⚠️ **Do not** put face recognition in the C++ real-time reflex path or make
> any `§27` safety/navigation decision depend on it. A wrong or slow face
> match must never be able to delay a TTC/stop action. Treat it exactly like
> the LLM layer: advisory, not safety-critical.

Conceptually it sits **downstream of YOLO person detection**: YOLO says "there
is a person at bbox X"; my module answers "and it's Grandpa (approved) /
someone you've met (provisional) / a stranger."

---

## 2. Strong recommendation: run it as its own service, not an import

Your `blind_assist.md` locks **Python 3.12.x** and **pinned
numpy/opencv/onnxruntime** with an explicit rule (`§5`): *"Do not upgrade
OpenCV / NumPy / ONNX Runtime versions without team approval — these break
C++/Python ABI compatibility."*

My module's pins **conflict** with that:

| Library | My part (`pyproject.toml` / `uv.lock`) | Your `blind_assist.md` |
|---------|----------------------------------------|------------------------|
| Python | **>= 3.13** | 3.12.x (locked) |
| numpy | 2.5.2 | pinned (likely older, shared with C++ ABI) |
| opencv-python | 5.0.0.93 | pinned |
| onnxruntime | 1.28.0 | pinned |
| insightface | 1.0.1 (pulls SCRFD + `w600k_mbf.onnx`) | not in your stack |

If you `import` my code into your FastAPI backend's venv, you will fight numpy
2.x / opencv 5.x / Python 3.13 against your pinned versions and risk breaking
the C++/pybind11 ABI your `§14` vision engine depends on.

**Clean resolution — and it's already your own rule (`§3`: "venv per
service"):** run face recognition as a **separate service in its own venv /
container**, and talk to it over the IPC you already use (`§15`):

- simplest: a tiny **FastAPI** endpoint (POST a frame/crop → get back a match
  result), or
- if you prefer message-passing: **ZeroMQ**, same as your Julia bridge.

That isolates my numpy/opencv/onnxruntime entirely from your backend and C++
ABI. No shared-venv version negotiation, no ABI risk. This is the recommended
path.

> If you'd rather merge it into one venv instead, that's a **team decision** —
> it means agreeing on a single numpy/opencv/onnxruntime/Python set that
> satisfies both my InsightFace stack and your C++ bindings. Doable, but that's
> the harder road and needs the version-approval process in your `§22`/`§28`.

---

## 3. The entire public API (there are only two objects)

Everything routes through **L2-normalised 512-d embeddings**, so cosine
similarity is a plain dot product. That invariant is assumed everywhere —
don't feed an un-normalised vector into the gallery.

### `Embedder` (`embedder.py`) — pixels → embeddings

```python
from embedder import Embedder
emb = Embedder()                       # first call downloads buffalo_s (~125 MB), see §5

faces = emb.embed(bgr_image)           # ALL faces, largest-first
# -> list of (embedding: np.ndarray[512], bbox: np.ndarray[4] int, det_score: float)

v = emb.embed_one(bgr_image)           # largest face only, or None (use for enrollment)
```

- **Input is an OpenCV BGR frame** (`np.ndarray`, H×W×3, `uint8`) — the same
  format your `§5` `opencv-python` tooling already produces. If your C++ side
  sends raw bytes over ZeroMQ/pybind11, decode to BGR before calling.
- **Largest-first ordering** is intentional (head-mounted camera → the person
  being addressed is the biggest face). For a static/dashboard camera you may
  want to pick by bbox proximity to a YOLO person track instead — your call.

### `Gallery` (`gallery.py`) — embeddings → identity + state

```python
from gallery import Gallery
g = Gallery.load("gallery.json")       # or Gallery() for empty

state, person, score = g.match(v)      # pure, read-only
state, person, score, enrolled = g.observe(v)   # match + update last_seen + maybe enroll
```

`match`/`observe` return one of **three states** — this is the contract your
UI / audio layer consumes:

| state | meaning | what you may do |
|-------|---------|-----------------|
| `"known"` | approved person, score ≥ `ANNOUNCE_T` | **announce name + `intro_text`** |
| `"seen"` | matched an **unapproved** person | acknowledge ("you've met them") — **never say a name** |
| `"unknown"` | nobody cleared the threshold | offer to enroll |

Building / persisting:

```python
g.add(pid, name, embedding, intro_text="...", approved=False)  # provisional by default
g.approve(pid)                          # caregiver action ONLY (see §4)
g.save("gallery.json")
```

That's the whole surface. No vector DB — the gallery is tiny (20–60 people)
and brute-force dot product is faster at this scale.

---

## 4. Invariants you MUST NOT break (these are safety/privacy features, not style)

These four rules are the reason this module is trustworthy around a vulnerable
user. They're the analog of your `§27` LLM-safety rule. If integration erodes
any of them, you've reintroduced a real-world harm:

1. **Provisional by default → never name an unapproved person.** `approved`
   starts `False`. Only `"known"` (approved) may assert a name; `"seen"` must
   never speak a name. **Do not** add any code path that flips `approved` from
   a high score, repeat sightings, or LLM inference — approval is a deliberate
   caregiver action only. This closes an elder-impersonation vector.

2. **Two thresholds, kept apart.** `ANNOUNCE_T` (say a name) is looser;
   `ENROLL_T` (write a new face into someone's template) is stricter.
   Announcing is reversible; poisoning a template is not. Don't collapse them
   or route enrollment through the announce threshold.

3. **Fix FAR first.** A false negative is silence (harmless). A false accept
   tells the user a stranger is their relative (harmful). Thresholds are
   chosen at a target false-accept rate, accepting whatever recall costs.
   Don't "tune up recall" by lowering `ANNOUNCE_T` without redoing the FAR
   analysis.

4. **L2-normalised embeddings everywhere.** Cosine == dot product only holds
   because vectors are unit-norm. `Embedder` normalises; keep it that way end
   to end.

---

## 5. Operational gotchas for a clean-environment / CI setup (`§28`, `§32`)

- **Model auto-download.** The first thing that imports `embedder.py` downloads
  the `buffalo_s` pack (~125 MB) to `~/.insightface/models/`. On a fresh
  container / CI runner (`§32` "green on a clean clone") this will either hit
  the network at first request or fail if offline. **Pre-fetch it in your
  Docker build** so runtime start-up is deterministic:

  ```python
  # prefetch step, run at image build time
  from insightface.app import FaceAnalysis
  FaceAnalysis(name="buffalo_s").prepare(ctx_id=-1, det_size=(640, 640))
  ```

  Or bake `~/.insightface/models/buffalo_s/` into the image. Note the exact
  recogniser file (`w600k_mbf.onnx`) is also shipped verbatim in
  `android_port/models/` — same weights, so you can pin it rather than trust
  the download.

- **CPU-only by default.** `Embedder` uses `CPUExecutionProvider`. Fine for the
  slow lane. If you add a GPU provider, re-verify scores are bit-stable enough
  that the calibrated threshold still holds.

- **Throttle it.** Don't run recognition at camera FPS. Run it on a **new YOLO
  person track** or **every N frames**, and reuse the last identity for a track.
  The reference `demo.py` also enforces a 30 s per-person announce cooldown so
  the user isn't told the same name repeatedly — replicate that in your audio
  layer.

---

## 6. Privacy — face embeddings are biometric PII (`§33`, `§26`)

Your `§33` already treats camera frames as sensitive; **face embeddings and
`gallery.json` are biometric identifiers and must be treated at least as
strictly**:

- **Never log** embeddings, raw crops, or `gallery.json` contents (extends your
  `§26` "never log raw camera frames"). Log the `state` and maybe a `pid`, not
  the vector or the person's name at INFO level.
- **Encrypt `gallery.json` at rest** where stored, and keep `intro_text`
  (free-text about a real person) out of any telemetry/Sentry payloads.
- Provisional-by-default (`§4.1`) is itself a privacy control: passively
  captured strangers never get named or promoted automatically.

---

## 7. Thresholds are preliminary and alignment-dependent

`ANNOUNCE_T = 0.6074` / `ENROLL_T = 0.6137` in `gallery.py` are **calibrated but
preliminary** (egocentric data, 5 people). Two consequences for you:

- **Single source of truth.** Read them from `gallery.py` (or the
  `Gallery(announce_t=..., enroll_t=...)` constructor). Don't hardcode the
  numbers in your backend/config — when calibration is re-run on more data they
  change, and I don't want two copies drifting apart.
- **They're tied to the InsightFace/SCRFD alignment.** If you ever swap the
  detector or preprocessing, the thresholds must be re-calibrated
  (`run_calibration.py`). See `android_port/CONTRACT.md §5` for the full
  reasoning.

---

## 8. The Android relay (what you forward, and what you don't)

Per the plan, the **on-device Android port is a separate deliverable** and you
are the relay. Everything the Android developer needs is self-contained in
**`android_port/`**:

- `CONTRACT.md` — the porting contract (preprocessing constants, match rules,
  thresholds, verification stages).
- `VERIFY.md` — the runbook (golden-vector parity + Stage-3 alignment check).
- `models/w600k_mbf.onnx` — the exact recogniser weights (runs on ONNX Runtime
  Mobile, **no conversion**).
- `reference/` — golden crops + `embeddings.json` for bit-for-bit verification.

**Forward the whole `android_port/` directory as-is.** One open item is called
out in the contract: **Stage-3 alignment parity is a joint, on-device check**
between the Android detector and SCRFD — it can't be closed before handoff, and
the thresholds above aren't "final" until it passes. Nothing else about my part
is blocking.

---

## 9. Git / merge mechanics (`§21`)

My repo currently commits to `main` directly (solo project). Your `§21` uses
`main` + `develop` + `feature/*` with PR review and Conventional Commits. If
you merge my code into the monorepo, land it on a **`feature/face-recognition`**
(or `feature/vision`) branch via PR — don't fast-forward my history onto your
`main`/`develop`. Commit style already matches (Conventional Commits).

---

## 10. Quick-start checklist for the integrator

- [ ] Decide: **separate service** (recommended, §2) vs shared venv (needs
      version-approval, §2).
- [ ] Stand up the module in its own Python **3.13** venv/container; `uv sync`.
- [ ] Pre-fetch `buffalo_s` at image-build time (§5).
- [ ] Expose `Embedder.embed` + `Gallery.observe` behind FastAPI or ZeroMQ (§2–3).
- [ ] Wire it into the **slow/Python lane**, downstream of YOLO person tracks,
      never into the C++/safety path (§1).
- [ ] Enforce: no naming of `"seen"` (unapproved); approval is caregiver-only;
      announce cooldown (§4, §5).
- [ ] Add embeddings + `gallery.json` to the "never log / encrypt at rest" set
      (§6).
- [ ] Read thresholds from `gallery.py`, not a hardcoded copy (§7).
- [ ] Forward `android_port/` unchanged to the Android developer (§8).

Questions on any of this: the design rationale lives in root `CLAUDE.md`,
`UBIQUITOUS-LANGUAGE.md` (glossary — please reuse the exact terms: *embedding,
gallery, template, provisional/approved, match state, FAR, portrait/egocentric*),
and `android_port/CONTRACT.md`.
