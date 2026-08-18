"""Pick the announce threshold at a stated false-accept rate.

This is the file that produces your reliability slide. The point is not to
get a high accuracy number -- it is to choose the operating point
*deliberately* and be able to say why.

Failure is asymmetric here. A false negative is silence, which is harmless.
A false accept tells a patient that a stranger is their son. So we fix FAR
first and report whatever recall that costs us.

Usage:
    from calibrate import calibrate, report
    res = calibrate(embeddings, labels, target_far=0.001)
    report(res, out_png="roc.png")
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def score_pairs(embeddings, labels):
    """All-pairs cosine scores, split into genuine and impostor.

    Embeddings must be L2-normalised (Embedder does this).
    """
    X = np.asarray(embeddings, dtype=np.float32)
    y = np.asarray(labels)
    S = X @ X.T
    iu = np.triu_indices(len(X), k=1)
    scores = S[iu]
    same = (y[iu[0]] == y[iu[1]])
    return scores[same], scores[~same]


def calibrate(embeddings, labels, target_far=0.001):
    """Return the threshold whose false-accept rate is <= target_far."""
    gen, imp = score_pairs(embeddings, labels)
    if len(gen) == 0 or len(imp) == 0:
        raise ValueError("need at least one genuine and one impostor pair")

    # threshold at the (1 - target_far) quantile of the impostor distribution
    thr = float(np.quantile(imp, 1.0 - target_far))
    far = float((imp >= thr).mean())
    tpr = float((gen >= thr).mean())

    return {
        "threshold": thr,
        "target_far": target_far,
        "achieved_far": far,
        "recall_at_threshold": tpr,
        "n_genuine": int(len(gen)),
        "n_impostor": int(len(imp)),
        "genuine": gen,
        "impostor": imp,
    }


def threshold_at_far(impostor, target_far):
    """Threshold at a given impostor false-accept rate.

    Reuses an already-computed impostor distribution so you can read several
    operating points off one calibration run -- e.g. a loose ANNOUNCE_T and a
    much stricter ENROLL_T. Same FAR-first logic as `calibrate`; poisoning a
    template is irreversible, so enroll just uses a smaller target_far.
    """
    thr = float(np.quantile(impostor, 1.0 - target_far))
    far = float((impostor >= thr).mean())
    return thr, far


def roc(gen, imp, n=400):
    """(far, tpr) curve by sweeping the threshold."""
    lo = min(gen.min(), imp.min())
    hi = max(gen.max(), imp.max())
    ts = np.linspace(lo, hi, n)
    far = np.array([(imp >= t).mean() for t in ts])
    tpr = np.array([(gen >= t).mean() for t in ts])
    return far, tpr, ts


def report(res, out_png=None, enroll_thr=None):
    gen, imp = res["genuine"], res["impostor"]
    far, tpr, _ = roc(gen, imp)
    auc = float(np.trapezoid(tpr[::-1], far[::-1]))

    print(f"  pairs            : {res['n_genuine']} genuine / "
          f"{res['n_impostor']} impostor")
    print(f"  target FAR       : {res['target_far']:.4%}")
    print(f"  threshold        : {res['threshold']:.4f}")
    print(f"  achieved FAR     : {res['achieved_far']:.4%}")
    print(f"  recall at thresh : {res['recall_at_threshold']:.2%}")
    print(f"  AUC              : {auc:.4f}")

    if out_png:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].hist(imp, bins=60, alpha=.65, label="impostor", density=True)
        ax[0].hist(gen, bins=60, alpha=.65, label="genuine", density=True)
        ax[0].axvline(res["threshold"], color="k", ls="--",
                      label=f"announce={res['threshold']:.3f}")
        if enroll_thr is not None:
            ax[0].axvline(enroll_thr, color="crimson", ls=":",
                          label=f"enroll={enroll_thr:.3f}")
        ax[0].set_xlabel("cosine similarity")
        ax[0].set_title("Score separation")
        ax[0].legend()

        ax[1].plot(far, tpr)
        ax[1].scatter([res["achieved_far"]], [res["recall_at_threshold"]],
                      color="k", zorder=5,
                      label=f"operating point\nFAR={res['achieved_far']:.4%}, "
                            f"recall={res['recall_at_threshold']:.1%}")
        ax[1].set_xscale("symlog", linthresh=1e-4)
        ax[1].set_xlabel("false accept rate (log)")
        ax[1].set_ylabel("recall")
        ax[1].set_title(f"ROC (AUC={auc:.4f})")
        ax[1].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(out_png, dpi=140)
        print(f"  wrote {out_png}")

    return auc
