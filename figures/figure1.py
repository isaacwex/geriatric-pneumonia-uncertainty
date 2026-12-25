"""Draws Figure 1 (training framework with gradient paths, and inference). Needs matplotlib and Pillow."""
import matplotlib
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.path import Path as P
from PIL import Image

have = {f.name for f in fm.fontManager.ttflist}
font = next(f for f in ("Arial", "Liberation Sans", "DejaVu Sans") if f in have)
plt.rcParams.update({"font.family": [font, "DejaVu Sans"], "savefig.bbox": "standard", "mathtext.fontset": "custom",
                     "mathtext.rm": font, "mathtext.it": font + ":italic", "mathtext.bf": font + ":bold", "mathtext.cal": font + ":italic"})
W, H = 6.75, 7.2                      # printed size in inches
INK, SL, OR, PU, GR, RED = "#000000", "#484848", "#A84300", "#4B2A8C", "#14603A", "#B00020"
FILL = {SL: "#F4F4F4", OR: "#FFF4E8", PU: "#F5F0FC", GR: "#EDF7F1"}
LP, LW = r"$\mathcal{L}_{\mathrm{primary}}$", r"$\mathcal{L}_{\mathrm{weak}}$"
TR = "Trainable: all layers"
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(H, 0)); ax.axis("off")

def txt(x, y, s, size=9, c=INK, w="normal", ha="center", **k):
    return ax.text(x, y, s, fontsize=size, color=c, weight=w, ha=ha, va="center", **k)

def box(x0, y0, x1, y1, title, lines, c, hh=.27, lead=.17, tag=None):
    st = "round,pad=0,rounding_size=0.06"
    def patch(**k): return ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=st, **k))
    patch(fc=FILL[c], ec="none", zorder=2); clip = patch(fc="none", ec="none")
    ax.add_patch(Rectangle((x0, y0), x1 - x0, hh, fc=c, ec="none", zorder=3)).set_clip_path(clip)
    patch(fc="none", ec=c, lw=1.6, zorder=4)
    txt((x0 + x1) / 2, y0 + hh / 2 + .005, title, 10, "white", "bold", zorder=5, linespacing=1.05)
    for i, l in enumerate(lines or []):
        t = l.startswith("Trainable")
        txt((x0 + x1) / 2, (y0 + hh + y1) / 2 + (i - (len(lines) - 1) / 2) * lead, l, 12 if "mathcal" in l else 9,
            RED if t else INK, "bold" if t else "normal", zorder=5)
    if tag: txt(x0 + .02, y0 - .085, tag, 8.5, c, "bold", ha="left")

def arrow(pts, c=INK, lw=1.7, grad=False):
    if grad:                          # dashed line, solid arrowhead
        (xa, ya), (xb, yb) = pts[-2:]; d = abs(xb - xa) + abs(yb - ya); f = 1 - .1 / d
        m = (xa + (xb - xa) * f, ya + (yb - ya) * f)
        ax.plot(*zip(*pts[:-1], m), color=RED, lw=lw, ls=(0, (3, 1.5)), zorder=1); pts, c = [m, pts[-1]], RED
    if len(pts) > 2: ax.plot(*zip(*pts[:-1]), color=c, lw=lw, solid_joinstyle="miter", solid_capstyle="projecting", zorder=1)
    ax.add_patch(FancyArrowPatch(path=P(pts[-2:]), arrowstyle="-|>,head_length=5,head_width=2.8", color=c, lw=lw,
                                 joinstyle="miter", capstyle="butt", zorder=1))

def panel(y0, y1, l, t):
    ax.add_patch(Rectangle((.04, y0), W - .08, y1 - y0, fc="white", ec="#7A8490", lw=1, zorder=0))
    txt(.15, y0 + .18, l, 12, w="bold", ha="left"); txt(.38, y0 + .18, t, 11, w="bold", ha="left")

def key(x, y, c, s):
    ax.add_patch(Rectangle((x, y - .06), .24, .12, fc=c, ec=c)); txt(x + .31, y, s, ha="left")

# ---------------- A: training
panel(.04, 5.42, "A", "Training (multi-task, weak supervision)")
key(.38, .45, SL, "Standard CNN component"); key(2.45, .45, OR, "Proposed component (training only)"); key(5.02, .45, PU, "Proposed objective")
arrow([(.32, .67), (.66, .67)]); txt(.73, .67, "Forward pass", ha="left")
arrow([(2.75, .67), (2.39, .67)], grad=True); txt(2.82, .67, "Gradient (backpropagation) through trainable layers", 9, RED, "bold", ha="left")
c1, c2, c3, c4 = (.12, 1.42), (1.98, 3.52), (3.80, 5.26), (5.46, 6.63)
r1, r2, r3 = (.98, 1.88), (2.16, 3.88), (4.16, 5.12)
box(c1[0], r1[0], c1[1], r1[1], "Input image x", ["frontal CXR, age ≥ 65", "224 × 224 pixels", "ImageNet-normalized"], SL)
box(c1[0], r2[0], c1[1], r2[1], "CNN backbone", ["ImageNet-pretrained", "", "Size of feature f:", "DenseNet121: 1,024", "ResNet50: 2,048", "VGG19-BN: 25,088", "", TR], SL, tag="STANDARD", lead=.172)
box(c2[0], r1[0], c2[1], r1[1], "Primary head", ["MLP → one logit z", "(the evaluated output)", TR], SL, tag="STANDARD")
box(c3[0], r1[0], c3[1], r1[1], "Primary loss", [LP, "BCE-with-logits(z, y)", "positive-class weight"], SL, lead=.185)
box(c2[0], r2[0], c3[1], r2[1], "Label construction", None, OR, tag="PROPOSED")
box(c2[0], r3[0], c2[1], r3[1], "Auxiliary label-\nambiguity head", ["MLP → three logits", TR], OR, hh=.42, lead=.19, tag="PROPOSED")
box(c3[0], r3[0], c3[1], r3[1], "Weak loss", [LW, "cross-entropy(logits, u)", "u ∈ {0, 1, 2}"], OR, lead=.185)
box(c4[0], r2[0], c4[1], r2[1], "Training\nobjective", [r"$\mathcal{L}_{\mathrm{total}}$ =", LP, "+ α · " + LW, "α = 0.5"], PU, hh=.42, lead=.23, tag="PROPOSED")
xl, yc, uc, y0 = 2.08, 4.68, 5.02, r2[0]
txt(xl, y0 + .38, "Dataset findings per image", w="bold", ha="left")
for x, s in ((yc, "y"), (uc, "u")): txt(x, y0 + .38, s, 10, w="bold", style="italic")
ax.plot([xl, 5.16], [y0 + .49] * 2, color=OR, lw=1.2, zorder=5)
for y, s, sub, a, b in ((.61, "Pneumonia present", ["takes priority over all findings"], 1, 1),
                        (.95, "Ambiguous opacity", ["ChestX-ray8: Consolidation, Edema, Infiltration", "CheXpert: Consolidation, Edema"], 0, 2),
                        (1.45, "All other groups (definite negative)", ["CheXpert: these outrank opacity"], 0, 0)):
    txt(xl, y0 + y, s, w="bold", ha="left", zorder=5); txt(yc, y0 + y, a, 10, w="bold", zorder=5); txt(uc, y0 + y, b, 10, w="bold", zorder=5)
    for i, q in enumerate(sub): txt(xl, y0 + y + .155 * (i + 1), q, 8.5, ha="left", zorder=5)
for y in (.85, 1.35): ax.plot([xl, 5.16], [y0 + y] * 2, color="#DDB995", lw=.6, zorder=5)
# forward pass
g1, f1, f3, g3 = 1.38, 1.70, 4.70, 4.98       # heights of gradient / forward arrows in the two rows
fx, gx, fy = 1.80, 1.57, 3.02
arrow([(1.05, r1[1]), (1.05, r2[0])])
ax.plot([c1[1], fx], [fy, fy], color=INK, lw=1.7, zorder=1)
arrow([(fx, fy), (fx, f1), (c2[0], f1)]); arrow([(fx, fy), (fx, f3), (c2[0], f3)])
ax.plot(fx, fy, "o", color=INK, ms=6, zorder=3); txt(1.90, fy - .01, "f", 11, w="bold", style="italic")
arrow([(c2[1], f1), (c3[0], f1)]); arrow([(c2[1], f3), (c3[0], f3)])
arrow([(4.60, r2[0]), (4.60, r1[1])], OR); txt(4.68, 2.02, "target y", ha="left")
arrow([(4.60, r2[1]), (4.60, r3[0])], OR); txt(4.68, 4.02, "target u", ha="left")
arrow([(c3[1], f1), (6.27, f1), (6.27, r2[0])]); arrow([(c3[1], f3), (6.27, f3), (6.27, r2[1])])
# backward pass: objective -> losses -> heads -> backbone
arrow([(6.48, r2[0]), (6.48, g1), (c3[1], g1)], grad=True); arrow([(c3[0], g1), (c2[1], g1)], grad=True)
arrow([(c2[0], g1), (gx, g1), (gx, 2.68), (c1[1], 2.68)], grad=True)
arrow([(6.48, r2[1]), (6.48, g3), (c3[1], g3)], grad=True); arrow([(c3[0], g3), (c2[1], g3)], grad=True)
arrow([(c2[0], g3), (gx, g3), (gx, 3.36), (c1[1], 3.36)], grad=True)
txt(5.98, 1.17, "gradient of\nprimary loss", 8.5, RED, "bold", linespacing=1.05)
txt(5.98, 5.16, "gradient of\nα × weak loss", 8.5, RED, "bold", linespacing=1.05)
txt(2.62, 5.28, "No layer is frozen. The two gradients add in the shared backbone.", 9, RED, "bold")
# ---------------- B: inference
panel(5.5, 7.16, "B", "Inference (what is evaluated in this study)"); key(5.12, 5.68, GR, "Model output")
xs = [(.12, 1.22), (1.46, 2.60), (2.84, 3.94), (4.18, 5.18), (5.42, 6.63)]
for (a, b), t, l, c in zip(xs, ["Input image x", "CNN backbone", "Primary head", "Probability", "Decision"],
        [["test CXR"], ["trained weights", "→ feature f"], ["logit z"], ["p = σ(z)"], ["pneumonia if p ≥ t", "t: F1-optimal"]], [SL, SL, SL, GR, GR]):
    box(a, 5.86, b, 6.52, t, l, c, hh=.26, lead=.16)
for p, q in zip(xs, xs[1:]): arrow([(p[1], 6.3), (q[0], 6.3)])
ax.add_patch(FancyBboxPatch((2.84, 6.65), 1.1, .42, boxstyle="round,pad=0,rounding_size=0.06", fc="#F4F4F4", ec="#5A5A5A", lw=1.4, ls=(0, (4, 2))))
txt(3.39, 6.78, "Auxiliary head", 9, "#333333", "bold"); txt(3.39, 6.95, "output not used", 8.5, "#333333")
txt(4.06, 6.86, "No uncertainty score is produced; the\nauxiliary output is not a calibrated\nuncertainty estimate.", ha="left", linespacing=1.15)
txt(.13, 6.86, "Models without the head: α = 0, so the\nauxiliary head receives no gradient\nand is not trained.", ha="left", linespacing=1.15)

fig.savefig("Figure1.png", dpi=600)
im = Image.open("Figure1.png").convert("RGB"); im.save("Figure1.png", dpi=(600, 600)); im.save("Figure1.tif", compression="tiff_lzw", dpi=(600, 600))
