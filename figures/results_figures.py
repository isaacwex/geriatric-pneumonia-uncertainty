"""
Figures 2-4 (training curves with the head), 8 (confusion matrices), 10 (ROC curves) and 11 (metrics).

    python figures/results_figures.py --matched <dir with test_<Arch>_with_final.csv> [--out .]

Figures 2-4 need only results/training_histories; the others need the saved test predictions of notebook 05
(Figures 8 and 11 use results/metrics_final_weights.csv).
"""
import argparse
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--matched"); ap.add_argument("--out", default="."); A = ap.parse_args()
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
def save(fig, name): fig.savefig(OUT / name, dpi=400, facecolor="white"); plt.close(fig)

for n, a in ((2, "DenseNet121"), (3, "VGG19"), (4, "ResNet50")):
    h = pd.read_csv(ROOT / f"results/training_histories/{a}_with_head_T4_history.csv"); e = h.epoch + 1; b = int(h.val_loss.idxmin()) + 1
    for s, tr, va, yl in (("a", "train_loss", "val_loss", "Total loss"), ("b", "train_f1", "val_f1", "F1-score (threshold 0.5)")):
        fig, ax = plt.subplots(figsize=(3.14, 1.88), layout="constrained")
        ax.plot(e, h[tr], "-o", ms=3, lw=1.3, color="#1f77b4", label="Training"); ax.plot(e, h[va], "--s", ms=3, lw=1.3, color="#d62728", label="Validation")
        ax.axvline(b, ls=(0, (4, 3)), color="#6B6B6B", lw=.9, zorder=0); ax.set(xlabel="Epoch", ylabel=yl, xticks=list(e)); fig.legend(loc="outside upper center", ncols=2); save(fig, f"Figure{n}{s}.png")

M = pd.read_csv(ROOT / "results/metrics_final_weights.csv").set_index("model"); plt.rcParams.update({"font.size": 11, "axes.spines.top": True, "axes.spines.right": True})
for s, a in (("a", "DenseNet121"), ("b", "VGG19"), ("c", "ResNet50")):
    m = M.loc[f"{a} with"]; c = np.array([[m.TN, m.FP], [m.FN, m.TP]]).astype(int); lab = ["Non-Pneumonia", "Pneumonia"]
    fig, ax = plt.subplots(figsize=(4.35, 3.65), layout="constrained"); im = ax.imshow(c, cmap="Blues", vmin=0, aspect="auto")
    for i in (0, 1):
        for j in (0, 1): ax.text(j, i, f"{c[i, j]:,}", ha="center", va="center", fontsize=14, color="white" if c[i, j] > c.max() / 2 else "black")
    ax.set_xticks([0, 1], lab); ax.set_yticks([0, 1], lab, rotation=90, va="center"); ax.set_xlabel("Predicted Label", fontweight="bold"); ax.set_ylabel("True Label", fontweight="bold"); fig.colorbar(im, ax=ax); save(fig, f"Figure8{s}.png")
    v = [m.auc, m.f1, m.precision, m.recall, m.specificity]; fig, ax = plt.subplots(figsize=(4.75, 2.85), layout="constrained")
    ax.bar(["ROC-AUC", "F1-Score", "Precision", "Recall", "Specificity"], v, color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"], alpha=.8, ec="black", lw=.8, width=.75)
    for i, x in enumerate(v): ax.text(i, x + .02, f"{x:.4f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, 1); ax.set_ylabel("Score", fontweight="bold"); ax.tick_params(axis="x", labelsize=9.5); save(fig, f"Figure11{s}.png")

if A.matched:
    plt.rcParams["font.size"] = 7.5; fig, (ax, az) = plt.subplots(1, 2, figsize=(5.23, 2.75), layout="constrained")
    for a, c, l in (("DenseNet121", "#2ca02c", "-"), ("ResNet50", "#ff7f0e", "--"), ("VGG19", "#1f77b4", ":")):
        d = pd.read_csv(Path(A.matched) / f"test_{a}_with_final.csv"); fp, tp, _ = roc_curve(d.y, d.prob)
        for x in (ax, az): x.plot(fp, tp, l, color=c, lw=1.3, label=f"{a} (AUC = {M.loc[f'{a} with', 'auc']:.4f})" if x is ax else None)
    ax.plot([0, 1], [0, 1], color="#6B6B6B", lw=.8, ls=(0, (2, 2)), label="Random classifier (AUC = 0.5)"); ax.plot([0, .4, .4, 0, 0], [.5, .5, .9, .9, .5], "k", lw=.6)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), ylabel="True positive rate (sensitivity)"); az.set(xlim=(0, .4), ylim=(.5, .9), title="Enlarged region")
    for x in (ax, az): x.set_xlabel("False positive rate (1 − specificity)")
    fig.legend(loc="outside lower center", ncols=2); save(fig, "Figure10.png")
