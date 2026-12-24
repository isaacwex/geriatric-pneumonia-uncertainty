"""
Matched comparison of the models with and without the auxiliary head, and variation between training runs
(Tables 1-3, Supplementary Tables S2-S4), from saved test predictions.

    python scripts/matched_comparison.py --matched <dir> --earlier <dir> [--out results]

--matched  test_<Arch>_with_<final|best>.csv            written by notebook 05 (matched T4 models with the head)
--earlier  test_<Arch>_without_fixed_<final|best>.csv   written by notebook 03 (matched T4 models without the head)
           test_<Arch>_with_<final|best>.csv            written by notebook 03 (initial run with the head, RTX A6000)

Images are paired by label group and file name (the two sets of files differ only in the image extension).
The two images with neither an AP nor a PA code are dropped. Per-image predictions are not shared.
"""
import argparse, json, math, os
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix, f1_score

ARCHS = ("DenseNet121", "ResNet50", "VGG19"); WEIGHTS = ("final", "best"); SEED = 42

def f1_opt_threshold(y, p, min_specificity=0.1):
    prec, rec, thr = precision_recall_curve(y, p)
    f = 2 * prec * rec / (prec + rec + 1e-8)
    neg = (y == 0); n_neg = neg.sum()
    best_i, best_f = None, -1
    for i, t in enumerate(thr):
        spec = ((p < t) & neg).sum() / n_neg
        if spec >= min_specificity and f[i] > best_f:
            best_i, best_f = i, f[i]
    t = thr[best_i] if best_i is not None else 0.5
    return max(float(t), 0.05)

def metrics_at(y, p, t):
    yhat = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(auc=roc_auc_score(y, p), f1=f1_score(y, yhat), precision=prec, recall=rec,
                specificity=tn / (tn + fp), threshold=t, TP=tp, FP=fp, TN=tn, FN=fn)


def _midrank(x):
    J = np.argsort(x, kind="mergesort"); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T; return out

def delong_test(y, p1, p2):
    """Fast DeLong (Sun & Xu, 2014) for two correlated ROC-AUCs."""
    y = np.asarray(y).astype(int); pos = y == 1; m, n = pos.sum(), (~pos).sum()
    aucs, v10, v01 = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        X, Y = p[pos], p[~pos]
        tx, ty, tz = _midrank(X), _midrank(Y), _midrank(np.concatenate([X, Y]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - tx) / n); v01.append(1 - (tz[m:] - ty) / m)
    S = np.cov(np.vstack(v10)) / m + np.cov(np.vstack(v01)) / n
    se = math.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1])
    z = (aucs[0] - aucs[1]) / se
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z)), se

def mcnemar_test(y, d1, d2):
    c1, c2 = d1 == y, d2 == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    if b + c == 0: return b, c, 1.0
    if b + c < 25:
        return b, c, min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5))   # exact
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)                                      # continuity-corrected
    return b, c, stats.chi2.sf(chi2, 1)


def fast_auc(y, p):
    r = rankdata(p); m = y.sum()
    return (r[y == 1].sum() - m * (m + 1) / 2) / (m * (len(y) - m))


def patient_groups(d):
    return list(d.reset_index(drop=True).groupby("patient_id").indices.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--matched", required=True); ap.add_argument("--earlier", required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--boot", type=int, default=2000); a_ = ap.parse_args()
    os.makedirs(a_.out, exist_ok=True); os.makedirs(os.path.join(a_.out, "initial_run"), exist_ok=True)
    key = lambda d: d.group + "/" + d.filename.str.replace(r"\.\w+$", "", regex=True)
    P, B = {}, None
    for a in ARCHS:
        for k in WEIGHTS:
            d = pd.read_csv(os.path.join(a_.matched, f"test_{a}_with_{k}.csv")); d["key"] = key(d)
            if B is None: B = d.copy(); assert B.key.is_unique
            assert (d.key.values == B.key.values).all(); P[a, "with", k] = d.prob.values
    for a in ARCHS:
        for v, tag in (("without", "without_fixed"), ("initial", "with")):
            for k in WEIGHTS:
                d = pd.read_csv(os.path.join(a_.earlier, f"test_{a}_{tag}_{k}.csv")); d["key"] = key(d); assert d.key.is_unique
                d = d.set_index("key").loc[B.key]
                for col in ("y", "view", "patient_id"): assert (d[col].values == B[col].values).all(), (a, v, k, col)
                P[a, v, k] = d.prob.values
    y = B.y.values; src = B.patient_id.str.split(":").str[0].values
    print(f"{len(B):,} images, {B.patient_id.nunique():,} patients, {y.sum():,} pneumonia")
    T = {c: f1_opt_threshold(y, p) for c, p in P.items()}
    save = lambda rows, name: (pd.DataFrame(rows).round(6).to_csv(os.path.join(a_.out, name), index=False), print("\n" + name), print(pd.DataFrame(rows).round(4).to_string(index=False)))

    for k in WEIGHTS:
        save([dict(model=f"{a} {v}", **metrics_at(y, P[a, v, k], T[a, v, k])) for a in ARCHS for v in ("with", "without")], f"metrics_{k}_weights.csv")
        save([dict(model=f"{a} with", **metrics_at(y, P[a, "initial", k], T[a, "initial", k])) for a in ARCHS], f"initial_run/metrics_{k}_weights.csv")

    gi = patient_groups(B)
    def paired(v1, v2, k):
        out = []
        for j, a in enumerate(ARCHS):
            p1, p2 = P[a, v1, k], P[a, v2, k]; d1, d2 = p1 >= T[a, v1, k], p2 >= T[a, v2, k]
            a1, a2, z, pv, _ = delong_test(y, p1, p2); rng = np.random.default_rng(SEED + j); da, df = [], []
            for _ in range(a_.boot):
                i = np.concatenate([gi[s] for s in rng.integers(0, len(gi), len(gi))]); yy = y[i]
                da.append(fast_auc(yy, p1[i]) - fast_auc(yy, p2[i])); df.append(f1_score(yy, d1[i]) - f1_score(yy, d2[i]))
            (l, h), (fl, fh) = np.percentile(da, [2.5, 97.5]), np.percentile(df, [2.5, 97.5])
            out.append(dict(arch=a, auc_1=a1, auc_2=a2, dAUC=a1 - a2, ci_lo=l, ci_hi=h, z=z, p=pv, dF1=f1_score(y, d1) - f1_score(y, d2), f1ci_lo=fl, f1ci_hi=fh))
        return out
    for k in WEIGHTS:
        save(paired("with", "without", k), f"with_vs_without_head_{k}_weights.csv")
        save(paired("with", "initial", k), f"matched_vs_initial_run_{k}_weights.csv")
        save(paired("initial", "without", k), f"initial_run/with_vs_without_head_{k}_weights.csv")
        rows = []
        for v in ("with", "without"):
            for a, b in (("DenseNet121", "ResNet50"), ("DenseNet121", "VGG19"), ("ResNet50", "VGG19")):
                a1, a2, z, pv, _ = delong_test(y, P[a, v, k], P[b, v, k])
                n1, n2, pm = mcnemar_test(y, (P[a, v, k] >= T[a, v, k]).astype(int), (P[b, v, k] >= T[b, v, k]).astype(int))
                rows.append(dict(head=v, A=a, B=b, dAUC=a1 - a2, z=z, p=pv, mcnemar_chi2=(abs(n1 - n2) - 1) ** 2 / (n1 + n2), mcnemar_p=pm))
        save(rows, f"architecture_tests_{k}_weights.csv")
    rows = []
    for a in ARCHS:
        for v in ("with", "without", "initial"):
            b, f, z, pv, _ = delong_test(y, P[a, v, "best"], P[a, v, "final"]); rows.append(dict(model=f"{a} {v}", auc_final=f, auc_best=b, d=b - f, p=pv))
    save(rows, "best_vs_final_weights.csv")
    rows = []
    for a in ARCHS:
        for w in ("AP", "PA"):
            q = B.view.values == w; p = P[a, "with", "final"][q]; rows.append(dict(model=a, view=w, images=int(q.sum()), prevalence=y[q].mean(), **metrics_at(y[q], p, f1_opt_threshold(y[q], p))))
    save(rows, "ap_pa_final_weights.csv")
    rows = []
    for k in WEIGHTS:
        for a in ARCHS:
            for s in ("CheXpert", "ChestX-ray8"):
                q = np.where(src == s)[0]; g = patient_groups(B.iloc[q]); r = dict(weights=k, model=a, dataset=s, images=len(q), pneumonia=int(y[q].sum()))
                for v in ("with", "without"):
                    p = P[a, v, k][q]; r[f"auc_{v}"] = fast_auc(y[q], p); rng = np.random.default_rng(SEED); o = []
                    for _ in range(1000):
                        i = np.concatenate([g[t] for t in rng.integers(0, len(g), len(g))]); yy = y[q][i]
                        if 0 < yy.sum() < len(yy): o.append(fast_auc(yy, p[i]))
                    r[f"lo_{v}"], r[f"hi_{v}"] = np.percentile(o, [2.5, 97.5])
                a1, a2, z, pv, _ = delong_test(y[q], P[a, "with", k][q], P[a, "without", k][q]); r.update(dAUC=a1 - a2, p=pv); rows.append(r)
    save(rows, "within_dataset.csv")


if __name__ == "__main__": main()
