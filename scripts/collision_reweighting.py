"""
Supplementary Table S1, panel E: test-set ROC-AUC after re-weighting the CheXpert test images to the
composition of all labelled CheXpert images before the file-name collisions.

    python scripts/collision_reweighting.py --matched <dir> --earlier <dir> [--out results]

--matched and --earlier are the prediction folders used by scripts/matched_comparison.py.
"""
import argparse, os
import numpy as np, pandas as pd

ARCHS = ("DenseNet121", "ResNet50", "VGG19")
# Supplementary Table S1, panel C, "before" column
TARGET = {"view": {"AP": .881, "PA": .119},
          "group": {"Pneumonia_Infectious": .259, "Weakly_Supervised_Uncertain": .008,
                    "Pleural_Extrapulmonary_Volume_Disease": .108, "Cardiomegaly": .540, "No_Finding": .085},
          "sex": {"Male": .567, "Female": .433}}
SCALE = 78608 / 45848      # labelled CheXpert images before / after the collisions

def weighted_auc(y, p, w):
    o = np.argsort(p, kind="mergesort"); y, p, w = y[o], p[o], w[o]
    _, i = np.unique(p, return_index=True)
    neg, pos = np.add.reduceat(w * (y == 0), i), np.add.reduceat(w * (y == 1), i)
    return (pos * (np.cumsum(neg) - neg / 2)).sum() / (neg.sum() * pos.sum())

def rake(d, n_iter=500):
    w = np.ones(len(d))
    for _ in range(n_iter):
        for col, share in TARGET.items():
            for level, s in share.items():
                m = d[col].values == level
                w[m] *= s / sum(share.values()) / (w[m].sum() / w.sum())
    return w * len(d) / w.sum()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matched", required=True); ap.add_argument("--earlier", required=True)
    ap.add_argument("--out", default="results"); a_ = ap.parse_args()
    key = lambda d: d.group + "/" + d.filename.str.replace(r"\.\w+$", "", regex=True)
    rows = []
    for k in ("final", "best"):
        for j, a in enumerate(ARCHS):
            d = pd.read_csv(os.path.join(a_.matched, f"test_{a}_with_{k}.csv")); d["key"] = key(d)
            e = pd.read_csv(os.path.join(a_.earlier, f"test_{a}_without_fixed_{k}.csv")); e["key"] = key(e)
            e = e.set_index("key").loc[d.key]; assert (e.y.values == d.y.values).all()
            d["p0"] = e.prob.values; d["sex"] = d.filename.str.extract(r"_(Male|Female)_", expand=False)
            cx = d.patient_id.str.startswith("CheXpert").values; w = rake(d[cx]); W = np.ones(len(d)); W[cx] = w * SCALE
            for name, s, ww in (("CheXpert", d[cx], w), ("Pooled", d, W)):
                y, p1, p0, one = s.y.values, s.prob.values, s.p0.values, np.ones(len(s))
                groups = list(s.reset_index(drop=True).groupby("patient_id").indices.values()); rng = np.random.default_rng(42 + j); b = []
                for _ in range(1000):
                    i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                    b.append(weighted_auc(y[i], p1[i], ww[i]) - weighted_auc(y[i], p0[i], ww[i]))
                lo, hi = np.percentile(b, [2.5, 97.5]); f = weighted_auc
                rows.append(dict(weights=k, model=a, test_set=name, with_observed=f(y, p1, one), with_reweighted=f(y, p1, ww),
                                 without_observed=f(y, p0, one), without_reweighted=f(y, p0, ww), dAUC_reweighted=f(y, p1, ww) - f(y, p0, ww), ci_lo=lo, ci_hi=hi))
    t = pd.DataFrame(rows).round(6); os.makedirs(a_.out, exist_ok=True); t.to_csv(os.path.join(a_.out, "collision_reweighting.csv"), index=False); print(t.round(4).to_string(index=False))

if __name__ == "__main__": main()
