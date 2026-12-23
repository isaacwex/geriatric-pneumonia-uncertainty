import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams['font.family'] = 'DejaVu Sans'

STD_FC, STD_EC = '#eef1f5', '#6b7787'      # conventional CNN components
PRO_FC, PRO_EC = '#fdeedd', '#c25e00'      # proposed components
OBJ_FC, OBJ_EC = '#efe9f8', '#6a45a8'      # proposed training objective
INF_FC, INF_EC = '#e5f3ea', '#2b7a4b'      # inference output
TXT = '#1d1d1d'

fig, ax = plt.subplots(figsize=(15, 9.6), dpi=300)
ax.set_xlim(0, 150); ax.set_ylim(0, 96); ax.axis('off')


def box(x, y, w, h, title, lines, fc, ec, ts=9.6, ls=8.0, dashed=False, lw=1.5, badge=None, alpha=1.0, tcolor=TXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec,
                                lw=lw, ls='--' if dashed else '-', alpha=alpha, zorder=2))
    ax.text(x + w / 2, y + h - 1.6, title, ha='center', va='top', fontsize=ts, fontweight='bold', color=tcolor, zorder=3)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 5.4 - i * 2.55, l, ha='center', va='top', fontsize=ls, color=tcolor, zorder=3)
    if badge:
        ax.text(x + w - 0.6, y + h + 0.2, badge, ha='right', va='center', fontsize=6.8, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.25', fc=ec, ec=ec), zorder=4)


def arr(x1, y1, x2, y2, color='#333', dashed=False, lw=1.4, text=None, tx=0, ty=1.2, rad=0.0, fs=7.4):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, lw=lw, color=color,
                                 ls='--' if dashed else '-', connectionstyle=f"arc3,rad={rad}", zorder=1))
    if text:
        ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, ha='center', va='bottom', fontsize=fs, color=color, style='italic')


def panel(y0, h, label, title):
    ax.add_patch(Rectangle((0.3, y0), 149.4, h, fc='none', ec='#bdbdbd', lw=1.0, zorder=0))
    ax.text(1.4, y0 + h - 1.2, f"{label}  {title}", ha='left', va='top', fontsize=11.5, fontweight='bold', color=TXT)


# ======================= A. TRAINING =======================
panel(33, 62.5, 'A', 'Training (multi-task, weak supervision)')

# label construction (proposed)
box(2, 44, 31, 41, 'Label construction', [
    'Dataset findings per image', '(ChestX-ray8 / CheXpert)', '',
    'Pneumonia present → y = 1, u = 1', '(takes priority over all findings)', '',
    'Pneumonia-mimicking opacity', '(ChestX-ray8: Consolidation, Edema,', 'Infiltration; CheXpert: Consolidation,', 'Edema) → y = 0, u = 2', '',
    'All other groups → y = 0, u = 0', '(CheXpert: these outrank opacity)'], PRO_FC, PRO_EC, badge='PROPOSED', ls=7.6)

# input
box(37, 70, 19, 15, 'Input image x', ['frontal CXR, age ≥ 65', '224 × 224, ImageNet norm.'], STD_FC, STD_EC, ls=7.0)

# backbone
box(37, 41, 19, 25, 'CNN backbone', ['ImageNet-pretrained,', 'fine-tuned', '', 'DenseNet121 → f ∈ ℝ¹⁰²⁴',
                                       'ResNet50 → f ∈ ℝ²⁰⁴⁸', 'VGG19-BN → f ∈ ℝ²⁵⁰⁸⁸'], STD_FC, STD_EC, ls=7.4,
    badge='STANDARD')
arr(46.5, 70, 46.5, 66.6)

# branch point
ax.plot([56.6, 62], [53.5, 53.5], color='#333', lw=1.4, zorder=1)
ax.add_patch(plt.Circle((62, 53.5), 0.8, color='#b03a2e', zorder=5))
ax.text(63.2, 55.6, 'shared\nfeature f', ha='left', va='bottom', fontsize=7.2, color='#b03a2e')
ax.plot([62, 62], [53.5, 77], color='#333', lw=1.4, zorder=1); arr(62, 77, 66, 77)
ax.plot([62, 62], [53.5, 44.5], color='#333', lw=1.4, zorder=1); arr(62, 44.5, 65.3, 44.5, color=PRO_EC)

# primary head (standard)
box(66, 70, 30, 15, 'Primary head (pneumonia)', ['MLP → one logit z_p', 'the classifier that is evaluated'], STD_FC, STD_EC,
    badge='STANDARD', ls=7.6)
# auxiliary head (proposed)
box(65.4, 38.5, 31, 15, 'Auxiliary label-ambiguity head', ['MLP → three logits (z₀, z₁, z₂)', 'training only'], PRO_FC, PRO_EC,
    badge='PROPOSED', ls=7.6, lw=2.0)

# losses
box(101, 70, 22, 15, 'ℒ_primary', ['BCE-with-logits(z_p, y)', 'positive-class weight'], STD_FC, STD_EC, ls=7.6)
box(101, 38.5, 22, 15, 'ℒ_weak', ['cross-entropy(z, u)', 'u ∈ {0, 1, 2}'], PRO_FC, PRO_EC, ls=7.6)
arr(96.4, 77.5, 100.6, 77.5)
arr(96.4, 46, 100.6, 46, color=PRO_EC)

# label arrows
ax.text(17.5, 42.2, 'y →  ℒ_primary      u →  ℒ_weak', ha='center', va='top', fontsize=7.2, color=PRO_EC, style='italic')

# combined objective (proposed)
box(127, 52, 21.5, 20, 'Training objective', ['ℒ = ℒ_primary + α·ℒ_weak', 'α = 0.5', '', 'one backward pass'], OBJ_FC, OBJ_EC,
    badge='PROPOSED', ls=7.8)
arr(123.4, 77.5, 135, 72.4, color=OBJ_EC, rad=-0.25)
arr(123.4, 46, 135, 51.6, color=OBJ_EC, rad=0.25)

# gradient path back to the backbone (contribution)
G='#b03a2e'
ax.plot([137.75, 137.75, 46.5], [51.6, 36.6, 36.6], color=G, lw=1.6, ls=(0, (4, 2)), zorder=1)
ax.add_patch(FancyArrowPatch((46.5, 36.6), (46.5, 40.5), arrowstyle='-|>', mutation_scale=12, lw=1.6, color=G, zorder=1))
ax.text(92, 35.9, 'gradient of α·ℒ_weak reaches the shared backbone: the auxiliary task only shapes the features f that the primary head uses',
        ha='center', va='top', fontsize=7.4, color='#b03a2e', style='italic')

# ======================= B. INFERENCE =======================
panel(0.5, 31.5, 'B', 'Inference (what is evaluated in this study)')
box(3, 6, 15, 16, 'Input image x', ['test CXR'], STD_FC, STD_EC, ls=7.6)
box(21, 6, 17, 16, 'CNN backbone', ['trained weights', '→ f'], STD_FC, STD_EC, ls=7.6)
box(42, 14, 22, 12, 'Primary head', ['logit z_p'], STD_FC, STD_EC, ls=7.6)
box(42, 2.2, 22, 9.5, 'Auxiliary head', ['discarded — not run'], '#f7f7f7', '#b5b5b5', ls=7.2, dashed=True, tcolor='#9a9a9a')
ax.plot([43, 63], [3, 11.2], color='#b5b5b5', lw=1.2); ax.plot([43, 63], [11.2, 3], color='#b5b5b5', lw=1.2)
box(67.8, 10, 22.6, 14, 'Pneumonia probability', ['p̂ = σ(z_p)'], INF_FC, INF_EC, ls=7.8)
box(94, 10, 24, 14, 'Decision', ['pneumonia if p̂ ≥ t', '(t: F1-optimal threshold)'], INF_FC, INF_EC, ls=7.6)
arr(18.4, 14, 20.6, 14); arr(38.4, 14, 41.6, 19.5); arr(64.4, 19.5, 67.6, 18); arr(90.8, 18, 93.6, 18)
ax.text(121.5, 25, 'Output: a pneumonia probability\nand decision only.\n\nNo uncertainty score is\nproduced; the auxiliary\nsoftmax is not calibrated\nand is never used.',
        ha='left', va='top', fontsize=7.4, color=TXT)

# legend
lx, ly = 2, 91.6
for i, (fc, ec, lab) in enumerate([(STD_FC, STD_EC, 'standard CNN component'), (PRO_FC, PRO_EC, 'proposed component (training only)'),
                                   (OBJ_FC, OBJ_EC, 'proposed training objective')]):
    x = 52 + i * 33
    ax.add_patch(FancyBboxPatch((x, ly - 1.1), 3.2, 2.2, boxstyle="round,pad=0.1", fc=fc, ec=ec, lw=1.4))
    ax.text(x + 4.2, ly, lab, ha='left', va='center', fontsize=8, color=TXT)
ax.text(37, 89.6, '', fontsize=8)
ax.text(121.5, 5.2, 'Models without the head: auxiliary\nloss off (α = 0), head not trained', ha='left', va='center', fontsize=8, color=TXT, style='italic')

plt.savefig('figure1.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('figure1.tif', dpi=300, bbox_inches='tight', facecolor='white', pil_kwargs={'compression': 'tiff_lzw'})
print('ok')
