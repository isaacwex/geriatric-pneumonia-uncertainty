"""
Paired comparison of a model WITH vs WITHOUT the auxiliary (uncertainty) head
on the same test images: DeLong test for dROC-AUC, McNemar test on decisions,
and a patient-level bootstrap 95% CI for dROC-AUC.

Input: one CSV per architecture with columns
    filename, patient_id, y_true, prob_with, prob_without
Optional thresholds (otherwise the F1-optimal threshold on this file is used,
which reproduces the manuscript's current, test-tuned operating points):
    --thr_with 0.4493 --thr_without 0.51

Producing the CSV inside the notebook (after loading both trained models):
    y, p_with, views, ages, sexes, pids, fnames, _ = get_test_predictions_with_metadata(model_with, test_loader)
    _, p_without = get_test_predictions_simple(model_without, test_loader)   # same loader order, shuffle=False
    import pandas as pd
    pd.DataFrame(dict(filename=fnames, patient_id=pids, y_true=y,
                      prob_with=p_with, prob_without=p_without)).to_csv("DenseNet121_paired.csv", index=False)
  Check that both prediction lists are in the same image order (test_loader must have shuffle=False).
  For CheXpert files use the "patientXXXXX" token as patient_id; for ChestX-ray8 the 8-digit id.

Usage:
    python paired_tests.py DenseNet121_paired.csv [--thr_with T1 --thr_without T2] [--boot 2000]
"""
import argparse, numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, f1_score

def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out

def delong(y, p1, p2):
    """Fast DeLong (Sun & Xu 2014) for two correlated AUCs."""
    y = np.asarray(y).astype(int); pos = y == 1; m, n = pos.sum(), (~pos).sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        p = np.asarray(p, float); X, Y = p[pos], p[~pos]
        tx, ty, tz = _midrank(X), _midrank(Y), _midrank(np.concatenate([X, Y]))
        auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(auc); v10.append((tz[:m] - tx) / n); v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))

def f1_opt_thr(y, p):
    best = (0, 0.5)
    for t in np.unique(np.quantile(p, np.linspace(0.01, 0.99, 400))):
        f = f1_score(y, p >= t, zero_division=0)
        if f > best[0]: best = (f, t)
    return best[1]

def mcnemar(y, d1, d2):
    c1, c2 = d1 == y, d2 == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    chi2 = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return b, c, chi2, stats.chi2.sf(chi2, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv"); ap.add_argument("--thr_with", type=float); ap.add_argument("--thr_without", type=float)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    df = pd.read_csv(a.csv); y = df.y_true.values.astype(int); pw, po = df.prob_with.values, df.prob_without.values
    auc_w, auc_o, z, p = delong(y, pw, po)
    tw = a.thr_with if a.thr_with is not None else f1_opt_thr(y, pw)
    to = a.thr_without if a.thr_without is not None else f1_opt_thr(y, po)
    b, c, chi2, pm = mcnemar(y, (pw >= tw).astype(int), (po >= to).astype(int))
    # patient-level bootstrap
    rng = np.random.default_rng(a.seed)
    groups = df.groupby("patient_id").indices; keys = list(groups); deltas = []
    for _ in range(a.boot):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        if y[idx].min() == y[idx].max(): continue
        deltas.append(roc_auc_score(y[idx], pw[idx]) - roc_auc_score(y[idx], po[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    f1w = f1_score(y, pw >= tw); f1o = f1_score(y, po >= to)
    print(f"File: {a.csv}  n={len(y)}  positives={y.sum()}  patients={len(keys)}")
    print(f"AUC with={auc_w:.4f} without={auc_o:.4f}  dAUC={auc_w-auc_o:+.4f}")
    print(f"DeLong z={z:.3f} p={p:.4f}")
    print(f"Patient bootstrap 95% CI for dAUC ({len(deltas)} resamples): [{lo:+.4f}, {hi:+.4f}]")
    print(f"Thresholds with={tw:.4f} without={to:.4f}; F1 with={f1w:.4f} without={f1o:.4f} dF1={f1w-f1o:+.4f}")
    print(f"McNemar: with-correct/without-wrong b={b}, with-wrong/without-correct c={c}, chi2={chi2:.3f}, p={pm:.4g}")

if __name__ == "__main__":
    main()
