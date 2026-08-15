"""Does adding every sighting to the gallery help or poison it?

Runs on synthetic embeddings, so it works before you have any data.
Compares three update policies under a given mislabel rate:

  none     -- never update; enrollment template is frozen
  naive    -- append every sighting above the announce threshold
  two_thr  -- append only above the (much stricter) enroll threshold

The result you want for the deck: naive-append degrades as mislabels
accumulate, two-threshold keeps the gain without the drift.

    python3 drift_sim.py
"""

import numpy as np


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-10)


def make_world(n_people=50, dim=128, spread=0.14, seed=0):
    """Each person is a direction; sightings are noisy versions of it.

    `spread` controls within-person variation -- higher means the same
    person looks more different across sightings (angle, lighting, blur).
    """
    rng = np.random.default_rng(seed)
    identities = unit(rng.normal(size=(n_people, dim)))

    def sighting(pid, s=None):
        s = spread if s is None else s
        return unit(identities[pid] + rng.normal(scale=s, size=dim))

    return identities, sighting, rng


def run(policy, n_people=50, n_rounds=40, mislabel=0.05,
        announce_t=0.22, enroll_t=0.32, max_emb=5, spread=0.14, seed=0):
    identities, sighting, rng = make_world(n_people, spread=spread, seed=seed)

    # enrollment: ONE frame per person, as passive capture gives you
    gallery = {p: [sighting(p, s=spread)] for p in range(n_people)}

    correct = []
    for _ in range(n_rounds):
        hits = 0
        for true_pid in range(n_people):
            # with probability `mislabel` the sighting is actually someone else
            src = (rng.integers(n_people) if rng.random() < mislabel
                   else true_pid)
            v = sighting(src)

            scores = {p: max(float(e @ v) for e in embs)
                      for p, embs in gallery.items()}
            pred, score = max(scores.items(), key=lambda kv: kv[1])
            if pred == true_pid:
                hits += 1

            if score < announce_t:
                continue
            if policy == "naive" and len(gallery[pred]) < max_emb:
                gallery[pred].append(v)
            elif policy == "two_thr" and score >= enroll_t \
                    and len(gallery[pred]) < max_emb:
                gallery[pred].append(v)
        correct.append(hits / n_people)
    return np.array(correct)


if __name__ == "__main__":
    print("Accuracy after 40 rounds of sightings, 50 people, "
          "single-frame enrollment")
    print("(mean of 5 seeds; 'start' = first 5 rounds, 'end' = last 5)\n")
    print(f"{'mislabel':>9} | {'policy':<9} {'start':>7} {'end':>8} {'delta':>8}")
    print("-" * 48)
    for ml in (0.00, 0.05, 0.15):
        for policy in ("none", "naive", "two_thr"):
            acc = np.stack([run(policy, mislabel=ml, seed=s)
                            for s in range(5)]).mean(axis=0)
            a, b = acc[:5].mean(), acc[-5:].mean()
            print(f"{ml:>8.0%}  | {policy:<9} {a:>6.1%} {b:>8.1%} {b - a:>+8.1%}")
        print()
