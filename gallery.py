"""The gallery: who we know, and how confidently.

Two design rules, both load-bearing:

1. TWO THRESHOLDS. Announcing a name is reversible; writing a new embedding
   into someone's template is not. So enrolling requires a much higher score
   than announcing. This is what stops gallery drift -- one confident
   mismatch poisoning a template and compounding.

2. PROVISIONAL BY DEFAULT. Anyone can claim to be anyone. Passively captured
   people are provisional until a caregiver approves them. Until then we will
   say "you have met this person before" but never assert a name.

Gallery is tiny (20-60 people), so matching is a brute-force dot product over
a stacked array. No index, no vector DB -- at this scale they are slower.
"""

import json
import time
import numpy as np
from dataclasses import dataclass, field, asdict

ANNOUNCE_T = 0.6074  # calibrated: egocentric, 0.1% FAR (preliminary, 5-person set)
ENROLL_T = 0.6137    # calibrated: egocentric, 0.001% FAR -- at the most-confusable impostor pair
MAX_EMB = 5         # embeddings kept per person


@dataclass
class Person:
    pid: str
    name: str
    intro_text: str = ""          # stored verbatim, never parsed
    approved: bool = False
    embeddings: list = field(default_factory=list)   # list of list[float]
    last_seen: float = 0.0
    seen_count: int = 0


class Gallery:
    def __init__(self, announce_t=ANNOUNCE_T, enroll_t=ENROLL_T):
        self.people = {}
        self.announce_t = announce_t
        self.enroll_t = enroll_t
        self._dirty = True
        self._mat = None      # (N, D) stacked embeddings
        self._owner = []      # row index -> pid

    # ---------- building ----------

    def add(self, pid, name, embedding, intro_text="", approved=False):
        p = self.people.get(pid)
        if p is None:
            p = Person(pid=pid, name=name, intro_text=intro_text, approved=approved)
            self.people[pid] = p
        p.embeddings.append(np.asarray(embedding, dtype=np.float32).tolist())
        self._dirty = True
        return p

    def approve(self, pid):
        self.people[pid].approved = True

    def _rebuild(self):
        rows, owner = [], []
        for pid, p in self.people.items():
            for e in p.embeddings:
                rows.append(e)
                owner.append(pid)
        self._mat = np.asarray(rows, dtype=np.float32) if rows else None
        self._owner = owner
        self._dirty = False

    # ---------- matching ----------

    def match(self, embedding):
        """Return (state, person, score).

        state is one of:
          "known"    -> approved match, safe to announce name + intro
          "seen"     -> matched someone unapproved; acknowledge only, no name
          "unknown"  -> nobody. Caller should open the mic and enroll.
        """
        if self._dirty:
            self._rebuild()
        if self._mat is None:
            return "unknown", None, 0.0

        v = np.asarray(embedding, dtype=np.float32)
        sims = self._mat @ v

        # a person's score is their best-matching embedding
        best = {}
        for pid, s in zip(self._owner, sims):
            if s > best.get(pid, -1.0):
                best[pid] = float(s)

        pid, score = max(best.items(), key=lambda kv: kv[1])
        if score < self.announce_t:
            return "unknown", None, score

        p = self.people[pid]
        return ("known" if p.approved else "seen"), p, score

    def observe(self, embedding, now=None):
        """Full sighting: match, update last-seen, and enroll if very confident.

        Returns (state, person, score, enrolled: bool)
        """
        now = now or time.time()
        state, p, score = self.match(embedding)
        if p is None:
            return state, None, score, False

        p.last_seen = now
        p.seen_count += 1

        enrolled = False
        if score >= self.enroll_t and len(p.embeddings) < MAX_EMB:
            p.embeddings.append(np.asarray(embedding, dtype=np.float32).tolist())
            self._dirty = True
            enrolled = True
        return state, p, score, enrolled

    # ---------- persistence ----------

    def save(self, path):
        with open(path, "w") as f:
            json.dump({pid: asdict(p) for pid, p in self.people.items()}, f)

    @classmethod
    def load(cls, path, **kw):
        g = cls(**kw)
        with open(path) as f:
            for pid, d in json.load(f).items():
                g.people[pid] = Person(**d)
        return g
