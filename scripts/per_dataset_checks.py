"""
Per-dataset checks from the saved test predictions (no GPU, no retraining, under a few minutes).

Usage:  python per_dataset_checks.py "<OUTPUT_DIR of notebook 03>\\predictions"
Reads test_<Arch>_with_final.csv / _with_best.csv and test_<Arch>_without_fixed_final.csv / _best.csv
(columns filename, patient_id, group, view, y, prob) and writes per_dataset_checks.txt next to them.
Needs numpy, pandas, scipy, scikit-learn.
"""
import math, os, sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score

ARCHS = ["DenseNet121", "ResNet50", "VGG19"]
D = sys.argv[1] if len(sys.argv) > 1 else "."
out = []
def say(s=""): print(s); out.append(str(s))

def load(arch, variant, kind):
    f = os.path.join(D, f"test_{arch}_{'with' if variant == 'with' else 'without_fixed'}_{kind}.csv")
    if not os.path.exists(f): return None
    d = pd.read_csv(f)
    d["source"] = np.where(d.filename.str.lower().str.startswith("chexpert"), "CheXpert", "ChestX-ray8")
    return d

def delong(y, p1, p2):
    y = np.asarray(y).astype(int); pos = y == 1; m, n = pos.sum(), (~pos).sum(); v10, v01, auc = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        tx, ty, tz = stats.rankdata(p[pos]), stats.rankdata(p[~pos]), stats.rankdata(np.r_[p[pos], p[~pos]])
        auc.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n)); v10.append((tz[:m] - tx) / n); v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    se = math.sqrt(max(S[0, 0] + S[1, 1] - 2 * S[0, 1], 1e-300)); z = (auc[0] - auc[1]) / se
    return auc[0], auc[1], z, 2 * stats.norm.sf(abs(z))

def boot_ci(d, B=1000, seed=42):
    rng = np.random.default_rng(seed); y, p = d.y.values, d.prob.values
    g = list(d.groupby("patient_id").indices.values()); r = []
    for _ in range(B):
        i = np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])
        if 0 < y[i].sum() < len(i): r.append(roc_auc_score(y[i], p[i]))
    return np.percentile(r, [2.5, 97.5])

def f1_thr(y, p):
    pr, rc, t = precision_recall_curve(y, p); f = 2 * pr * rc / (pr + rc + 1e-8)
    return max(float(t[np.argmax(f[:-1])]), 0.05)

def mcnemar(y, a, b):
    b1, c1 = int(((a == y) & (b != y)).sum()), int(((a != y) & (b == y)).sum())
    chi = (abs(b1 - c1) - 1) ** 2 / (b1 + c1) if b1 + c1 else 0.0
    return chi, stats.chi2.sf(chi, 1)

first = next((load(a, "with", "final") for a in ARCHS if load(a, "with", "final") is not None), None)
if first is None: sys.exit(f"No prediction files (test_<Arch>_with_final.csv) found in {D}")
say(f"Test images: {len(first):,} (paper: 12,220); pneumonia: {int(first.y.sum()):,} (paper: 2,421)")
say("\nTest images and pneumonia prevalence by source and view")
say(first.groupby(["source", "view"]).y.agg(images="size", pneumonia="sum", prevalence="mean").round(4).to_string())
say("\nLabel group by source"); say(pd.crosstab(first.group, first.source).to_string())
only = first.source.eq("CheXpert").astype(int)
say(f"\nROC-AUC obtained from the dataset of origin alone (no image content): {roc_auc_score(first.y, only):.4f}")

for kind in ("final", "best"):
    say(f"\n===== {kind} weights =====")
    for arch in ARCHS:
        w, o = load(arch, "with", kind), load(arch, "without", kind)
        for name, d in (("with", w), ("without", o)):
            if d is None: say(f"{arch} {name}: file missing"); continue
            for s, x in [("pooled", d)] + list(d.groupby("source")):
                if x.y.nunique() < 2: continue
                lo, hi = boot_ci(x)
                say(f"{arch:12s} {name:8s} {s:12s} n={len(x):6,} pos={int(x.y.sum()):5,}  ROC-AUC {roc_auc_score(x.y, x.prob):.4f} ({lo:.4f} to {hi:.4f})")
        if w is not None and o is not None:
            assert (w.filename.values == o.filename.values).all()
            for s in ("CheXpert", "ChestX-ray8"):
                k = (w.source == s).values
                if k.any() and w.y[k].nunique() == 2:
                    a, b, z, p = delong(w.y.values[k], w.prob.values[k], o.prob.values[k])
                    say(f"{arch:12s} with - without, {s}: dAUC {a-b:+.4f}, DeLong p = {p:.4f}")

say("\n===== Architecture comparisons, models with the head, final weights =====")
F = {a: load(a, "with", "final") for a in ARCHS}
for a, b, ref in (("VGG19", "ResNet50", "VGG19"), ("VGG19", "DenseNet121", "VGG19"), ("ResNet50", "DenseNet121", "ResNet50")):
    if F[a] is None or F[b] is None: continue
    y = F[a].y.values; pa, pb = F[a].prob.values, F[b].prob.values
    A, B, z, p = delong(y, pa, pb); say(f"{a} vs {b}: dAUC {A-B:+.4f}, Z = {z:.3f}, p = {p:.4f}")
    for t, lab in {f1_thr(y, F[ref].prob.values): "re-evaluated F1-optimal threshold", (0.5842 if ref == "VGG19" else 0.5918): "threshold used in the paper"}.items():
        c, pm = mcnemar(y, (pa >= t).astype(int), (pb >= t).astype(int))
        say(f"    McNemar at {t:.4f} ({lab} of {ref}): chi2 = {c:.4f}, p = {pm:.6f}")
open(os.path.join(D, "per_dataset_checks.txt"), "w", encoding="utf-8").write("\n".join(out))
print("\nSaved", os.path.join(D, "per_dataset_checks.txt"))
