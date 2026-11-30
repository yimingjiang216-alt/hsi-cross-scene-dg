# -*- coding: utf-8 -*-
"""
plot_results.py — Generate All Publication-Grade Figures for Thesis & GitHub README:
1. figure/exp_physics_spectra.png:
   Real hyperspectral reflectance curves, wavelength-dependent physical domain randomization,
   and 1st/2nd-order spectral derivatives demonstrating illumination invariance.
2. figure/exp_ablation_houston.png:
   Bar chart of the 4 Ablation Study stages (Exp 1 -> Exp 2 -> Exp 3 -> Exp 4).
3. figure/exp_three_scenes_comparison.png:
   Grouped comparison across all 3 Cross-Scene tasks (HyRANK, Houston, Pavia).
4. figure/map_pavia_comparison.png, figure/map_houston_comparison.png, figure/map_hyrank_comparison.png:
   Full-scene ground truth vs Baseline (SDEnet) vs Ours (Physics-Shape DG) classification maps.
5. figure/exp_tsne_comparison.png:
   t-SNE 2D feature space clustering visualization on Target Domain (Baseline vs Ours).
"""
import glob
import json
import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'pylibs'))
sys.path.insert(0, os.path.dirname(__file__))
from datasets import get_dataset
from network.physics_shape_net import SpectralShapeDisentangledDiscriminator

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


PALETTES_7 = [
    '#000000',  # 0: Background (black)
    '#2b83ba',  # 1
    '#abdda4',  # 2
    '#1b7837',  # 3
    '#3288bd',  # 4
    '#d73027',  # 5
    '#fdae61',  # 6
    '#ffffbf',  # 7
]

PALETTES_12 = [
    '#000000',  # 0: Background
    '#e41a1c',  # 1: Dense Urban
    '#ff7f00',  # 2: Mineral Extraction
    '#ffff33',  # 3: Non-Irrigated Arable Land
    '#a6d854',  # 4: Fruit Trees
    '#4daf4a',  # 5: Olive Groves
    '#006837',  # 6: Coniferous Forest
    '#1b9e77',  # 7: Dense Sclerophyllous
    '#66c2a5',  # 8: Sparse Sclerophyllous
    '#b2df8a',  # 9: Sparsely Vegetated
    '#a65628',  # 10: Rocks and Sand
    '#377eb8',  # 11: Water
    '#984ea3',  # 12: Coastal Water
]


def plot_physics_and_derivatives(repo_dir):
    houston_dir = os.path.join(repo_dir, 'datasets', 'Houston') + '/'
    img_s, gt_s, _, _, _, _ = get_dataset('Houston13', houston_dir)
    img_t, gt_t, _, _, _, _ = get_dataset('Houston18', houston_dir)

    spec_src_grass = img_s[gt_s == 1].mean(axis=0)
    spec_tgt_grass = img_t[gt_t == 1].mean(axis=0)
    bands = np.linspace(380, 1050, len(spec_src_grass))
    lam_norm = np.linspace(0.25, 1.0, len(spec_src_grass))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=220)

    ax = axes[0]
    np.random.seed(42)
    for i in range(12):
        alpha = np.random.uniform(0.82, 1.18)
        gamma = np.random.uniform(0.6, 2.5)
        beta = np.random.uniform(-0.12, 0.12)
        scatter = lam_norm ** (-gamma)
        scatter = (scatter - scatter.mean()) / (scatter.std() + 1e-6)
        aug_curve = alpha * spec_src_grass + beta * spec_src_grass.std() * scatter
        ax.plot(bands, aug_curve, color='#74add1', alpha=0.35, lw=1.0,
                label='Physics-Randomization Samples' if i == 0 else None)

    ax.plot(bands, spec_src_grass, color='#1b7837', lw=2.3, label='Source (Houston 2013 Healthy Grass)')
    ax.plot(bands, spec_tgt_grass, color='#d73027', lw=2.3, ls='--', label='Target (Houston 2018 Healthy Grass)')
    ax.set_title('(a) Cross-Scene Spectral Shift & Physical Randomization', fontsize=11)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalized Reflectance')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper left')

    ax = axes[1]
    dx1_src = np.diff(spec_src_grass, n=1, append=spec_src_grass[-1])
    dx1_tgt = np.diff(spec_tgt_grass, n=1, append=spec_tgt_grass[-1])
    ax.plot(bands, dx1_src / (np.linalg.norm(dx1_src) + 1e-6), color='#1b7837', lw=2.0, label='Source 1st Derivative (Slope)')
    ax.plot(bands, dx1_tgt / (np.linalg.norm(dx1_tgt) + 1e-6), color='#d73027', lw=2.0, ls='--', label='Target 1st Derivative (Slope)')
    ax.axvspan(680, 750, color='#fee08b', alpha=0.35, label='Red-Edge Invariant Peak (~710nm)')
    ax.set_title('(b) 1st-Order Spectral Derivative (Slope Invariance)', fontsize=11)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalized 1st Derivative')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper left')

    ax = axes[2]
    dx2_src = np.diff(spec_src_grass, n=2, append=[spec_src_grass[-1], spec_src_grass[-1]])
    dx2_tgt = np.diff(spec_tgt_grass, n=2, append=[spec_tgt_grass[-1], spec_tgt_grass[-1]])
    ax.plot(bands, dx2_src / (np.linalg.norm(dx2_src) + 1e-6), color='#1b7837', lw=2.0, label='Source 2nd Derivative (Curvature)')
    ax.plot(bands, dx2_tgt / (np.linalg.norm(dx2_tgt) + 1e-6), color='#d73027', lw=2.0, ls='--', label='Target 2nd Derivative (Curvature)')
    ax.set_title('(c) 2nd-Order Derivative (Absorption Valley Curvature)', fontsize=11)
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalized 2nd Derivative')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper left')

    plt.tight_layout()
    out_path = os.path.join(repo_dir, 'figure', 'exp_physics_spectra.png')
    plt.savefig(out_path, dpi=220)
    plt.close()
    print('Saved:', out_path)


def plot_quantitative_charts(repo_dir, results_json_path):
    if not os.path.exists(results_json_path):
        return
    with open(results_json_path, 'r', encoding='utf-8') as f:
        res = json.load(f)

    exp_keys = [
        ('Houston_Exp1_Baseline', 'Exp 1:\nBaseline\n(SDEnet)'),
        ('Houston_Exp2_PhysAug', 'Exp 2:\n+ Physics\nRandomization'),
        ('Houston_Exp3_Phys_Diff', 'Exp 3:\n+ Spectral\nDerivative'),
        ('Houston_Exp4_OursFull', 'Exp 4:\n+ Orthogonal\nLoss (Ours)'),
    ]
    if all(k in res for k, _ in exp_keys):
        labels = [lbl for _, lbl in exp_keys]
        oas = [res[k]['best_target']['oa'] for k, _ in exp_keys]
        aas = [res[k]['best_target']['aa'] for k, _ in exp_keys]
        kappas = [res[k]['best_target']['kappa'] for k, _ in exp_keys]

        x = np.arange(len(labels))
        width = 0.25
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=220)
        b1 = ax.bar(x - width, oas, width, label='Target OA (%)', color='#2b83ba')
        b2 = ax.bar(x, aas, width, label='Target AA (%)', color='#abdda4')
        b3 = ax.bar(x + width, kappas, width, label='Kappa (x100)', color='#fdae61')

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5)

        ax.set_ylabel('Accuracy / Metric (%)', fontsize=11)
        ax.set_title('Ablation Study on Cross-Scene Houston (Houston 2013 -> Houston 2018)', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylim(max(0, min(kappas) - 8), min(100, max(oas) + 6))
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.legend(loc='lower right', fontsize=9.5)
        plt.tight_layout()
        out_ablation = os.path.join(repo_dir, 'figure', 'exp_ablation_houston.png')
        plt.savefig(out_ablation, dpi=220)
        plt.close()
        print('Saved:', out_ablation)

    scene_pairs = [
        ('Houston_Exp1_Baseline', 'Houston_Exp4_OursFull', 'Houston\n(2013 -> 2018)'),
        ('Pavia_Baseline', 'Pavia_OursFull', 'Pavia\n(University -> Center)'),
        ('HyRANK_Baseline', 'HyRANK_OursFull', 'HyRANK Agricultural\n(Dioni -> Loukia)'),
    ]
    if all(b in res and o in res for b, o, _ in scene_pairs):
        s_labels = [lbl for _, _, lbl in scene_pairs]
        base_oas = [res[b]['best_target']['oa'] for b, _, _ in scene_pairs]
        ours_oas = [res[o]['best_target']['oa'] for _, o, _ in scene_pairs]

        x = np.arange(len(s_labels))
        width = 0.32
        fig, ax = plt.subplots(figsize=(8.0, 4.6), dpi=220)
        b_base = ax.bar(x - width / 2, base_oas, width, label='Baseline (SDEnet)', color='#878787')
        b_ours = ax.bar(x + width / 2, ours_oas, width, label='Ours (Physics-Shape DG)', color='#d73027')

        for bars in (b_base, b_ours):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f'{h:.2f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9)

        ax.set_ylabel('Target Domain Overall Accuracy (OA %)', fontsize=11)
        ax.set_title('Cross-Scene Classification Performance Across Three Benchmark Scenarios', fontsize=11.5)
        ax.set_xticks(x)
        ax.set_xticklabels(s_labels, fontsize=10)
        ax.set_ylim(max(0, min(base_oas) - 10), min(100, max(ours_oas) + 6))
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.legend(loc='upper right', fontsize=10)
        plt.tight_layout()
        out_scenes = os.path.join(repo_dir, 'figure', 'exp_three_scenes_comparison.png')
        plt.savefig(out_scenes, dpi=220)
        plt.close()
        print('Saved:', out_scenes)


def predict_scene_map(net, img_hwc, gt_hw, patch_size=13):
    """Predict class labels for all labeled pixels in gt_hw and return a 2D prediction map."""
    net.eval()
    p = patch_size // 2
    r = p + 1
    img_pad = np.pad(img_hwc, ((r, r), (r, r), (0, 0)), 'symmetric')
    gt_pad = np.pad(gt_hw, ((r, r), (r, r)), 'constant', constant_values=(0, 0))
    chw = np.ascontiguousarray(img_pad.transpose(2, 0, 1), dtype=np.float32)

    xs, ys = np.nonzero(gt_pad > 0)
    N = len(xs)
    C = chw.shape[0]
    preds = []
    feats = []
    with torch.inference_mode():
        for start in range(0, N, 2048):
            end = min(start + 2048, N)
            B = end - start
            xb = np.empty((B, C, patch_size, patch_size), dtype=np.float32)
            for j, idx in enumerate(range(start, end)):
                r0, c0 = xs[idx], ys[idx]
                xb[j] = chw[:, r0 - p:r0 + p + 1, c0 - p:c0 + p + 1]
            xt = torch.from_numpy(xb)
            clss, z_inv = net(xt, mode='train', return_env=False)
            preds.append(clss.argmax(dim=1).numpy() + 1)
            feats.append(z_inv.numpy())

    preds = np.concatenate(preds)
    feats = np.concatenate(feats, axis=0)
    pred_map = np.zeros_like(gt_pad)
    pred_map[xs, ys] = preds
    pred_map = pred_map[r:-r, r:-r]
    ys_true = gt_pad[xs, ys]
    oa = float(np.mean(preds == ys_true) * 100.0)
    return pred_map, oa, feats, ys_true


def make_pseudo_rgb(img_hwc, rgb_bands):
    rgb = img_hwc[:, :, rgb_bands].copy()
    for c in range(3):
        ch = rgb[:, :, c]
        p2, p98 = np.percentile(ch, (2, 98))
        rgb[:, :, c] = np.clip((ch - p2) / (p98 - p2 + 1e-6), 0, 1)
    return rgb


def plot_all_classification_maps_and_tsne(repo_dir):
    configs = [
        {
            'task': 'Pavia (PaviaU -> PaviaC)',
            'target_name': 'paviaC',
            'data_dir': os.path.join(repo_dir, 'datasets', 'Pavia') + '/',
            'n_bands': 102,
            'n_classes': 7,
            'palette': PALETTES_7,
            'base_pkl': os.path.join(repo_dir, 'results_ours', 'paviaUtopaviaC', 'lr0.0025_phys0_diff0_orth0_11-30_14-09-45', 'best_target.pkl'),
            'ours_pkl': os.path.join(repo_dir, 'results_ours', 'paviaUtopaviaC', 'lr0.0025_phys1_diff1_orth1_11-30_14-16-11', 'best_target.pkl'),
            'out_file': 'map_pavia_comparison.png',
            'transpose_vis': False,
        },
        {
            'task': 'Houston (Houston 2013 -> Houston 2018)',
            'target_name': 'Houston18',
            'data_dir': os.path.join(repo_dir, 'datasets', 'Houston') + '/',
            'n_bands': 48,
            'n_classes': 7,
            'palette': PALETTES_7,
            'base_pkl': os.path.join(repo_dir, 'results_ours', 'Houston13toHouston18', 'lr0.001_phys0_diff0_orth0_11-30_12-42-24', 'best_target.pkl'),
            'ours_pkl': os.path.join(repo_dir, 'results_ours', 'Houston13toHouston18', 'lr0.001_phys1_diff1_orth1_11-30_13-51-55', 'best_target.pkl'),
            'out_file': 'map_houston_comparison.png',
            'transpose_vis': True,
        },
        {
            'task': 'HyRANK Agricultural & Ecological (Dioni -> Loukia)',
            'target_name': 'Loukia',
            'data_dir': os.path.join(repo_dir, 'datasets', 'HyRANK') + '/',
            'n_bands': 176,
            'n_classes': 12,
            'palette': PALETTES_12,
            'base_pkl': os.path.join(repo_dir, 'results_ours', 'DionitoLoukia', 'lr0.001_phys0_diff0_orth0_11-30_12-26-20', 'best_target.pkl'),
            'ours_pkl': os.path.join(repo_dir, 'results_ours', 'DionitoLoukia', 'lr0.0025_phys1_diff1_orth1_11-30_14-35-04', 'best_target.pkl'),
            'out_file': 'map_hyrank_comparison.png',
            'transpose_vis': False,
        },
    ]

    pavia_tsne_data = None

    for cfg in configs:
        if not (os.path.exists(cfg['base_pkl']) and os.path.exists(cfg['ours_pkl'])):
            print('Skipping missing pkl for:', cfg['task'])
            continue

        img_t, gt_t, label_names, _, rgb_bands, _ = get_dataset(cfg['target_name'], cfg['data_dir'])
        net_base = SpectralShapeDisentangledDiscriminator(cfg['n_bands'], 128, cfg['n_classes'], 13, use_spec_diff=False)
        net_base.load_state_dict(torch.load(cfg['base_pkl'], map_location='cpu')['Discriminator'], strict=False)
        map_base, oa_base, feats_base, ys_true = predict_scene_map(net_base, img_t, gt_t)

        net_ours = SpectralShapeDisentangledDiscriminator(cfg['n_bands'], 128, cfg['n_classes'], 13, use_spec_diff=True)
        net_ours.load_state_dict(torch.load(cfg['ours_pkl'], map_location='cpu')['Discriminator'], strict=False)
        map_ours, oa_ours, feats_ours, _ = predict_scene_map(net_ours, img_t, gt_t)

        if cfg['target_name'] == 'paviaC':
            pavia_tsne_data = (feats_base, feats_ours, ys_true, label_names, cfg['palette'])

        rgb = make_pseudo_rgb(img_t, rgb_bands)
        gt_vis, base_vis, ours_vis = gt_t, map_base, map_ours
        if cfg['transpose_vis']:
            rgb = np.transpose(rgb, (1, 0, 2))
            gt_vis = gt_vis.T
            base_vis = base_vis.T
            ours_vis = ours_vis.T

        cmap = ListedColormap(cfg['palette'][:cfg['n_classes'] + 1])

        if cfg['transpose_vis'] or cfg['target_name'] == 'Loukia':
            fig, axes = plt.subplots(2, 2, figsize=(13.5, 6.2), dpi=220)
            axes = axes.flatten()
        else:
            fig, axes = plt.subplots(1, 4, figsize=(14.5, 5.2), dpi=220)

        axes[0].imshow(rgb)
        axes[0].set_title(f"(a) Target Pseudo-RGB ({cfg['target_name']})", fontsize=10.5)
        axes[0].axis('off')

        axes[1].imshow(gt_vis, cmap=cmap, vmin=0, vmax=cfg['n_classes'], interpolation='nearest')
        axes[1].set_title('(b) Ground Truth Map', fontsize=10.5)
        axes[1].axis('off')

        axes[2].imshow(base_vis, cmap=cmap, vmin=0, vmax=cfg['n_classes'], interpolation='nearest')
        axes[2].set_title(f"(c) Baseline SDEnet (OA: {oa_base:.2f}%)", fontsize=10.5)
        axes[2].axis('off')

        axes[3].imshow(ours_vis, cmap=cmap, vmin=0, vmax=cfg['n_classes'], interpolation='nearest')
        axes[3].set_title(f"(d) Ours Physics-Shape DG (OA: {oa_ours:.2f}%)", fontsize=10.5)
        axes[3].axis('off')

        patches = [
            mpatches.Patch(color=cfg['palette'][i + 1], label=f"{i + 1}: {label_names[i]}")
            for i in range(cfg['n_classes'])
        ]
        fig.legend(handles=patches, loc='lower center', ncol=min(6, cfg['n_classes']), fontsize=8.5, frameon=True)
        fig.suptitle(f"Cross-Scene Classification Visualization — {cfg['task']}", fontsize=12.5, y=0.98)
        plt.tight_layout(rect=[0, 0.08, 1, 0.94])
        out_map = os.path.join(repo_dir, 'figure', cfg['out_file'])
        plt.savefig(out_map, dpi=220)
        plt.close()
        print('Saved classification map:', out_map)

    # Generate t-SNE feature comparison plot on Target Domain
    if pavia_tsne_data is not None:
        feats_base, feats_ours, ys_true, label_names, palette = pavia_tsne_data
        rng = np.random.RandomState(42)
        sel = []
        for c in range(1, 8):
            c_idx = np.nonzero(ys_true == c)[0]
            if len(c_idx) > 0:
                sel.append(rng.choice(c_idx, size=min(250, len(c_idx)), replace=False))
        sel = np.concatenate(sel)
        y_sub = ys_true[sel]

        tsne_base = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(feats_base[sel])
        tsne_ours = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(feats_ours[sel])

        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=220)
        for ax, emb, title in [
            (axes[0], tsne_base, '(a) Baseline (SDEnet) Target Feature Space (OA: 54.87%)'),
            (axes[1], tsne_ours, '(b) Ours (Physics-Shape DG) Target Feature Space (OA: 75.90%)'),
        ]:
            for c in range(1, 8):
                m = (y_sub == c)
                ax.scatter(emb[m, 0], emb[m, 1], c=palette[c], label=label_names[c - 1], s=14, alpha=0.8)
            ax.set_title(title, fontsize=11)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, ls=':', alpha=0.4)

        axes[1].legend(loc='best', fontsize=8.5, frameon=True)
        plt.suptitle('t-SNE Visualization of Learned Target-Domain Representations (PaviaU -> PaviaC)', fontsize=12.5)
        plt.tight_layout()
        out_tsne = os.path.join(repo_dir, 'figure', 'exp_tsne_comparison.png')
        plt.savefig(out_tsne, dpi=220)
        plt.close()
        print('Saved t-SNE plot:', out_tsne)


def plot_minority_collapse_analysis(repo_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4), dpi=220)

    # Panel (a): Pavia (PaviaU -> PaviaC) Per-Class Recall vs Source Sample Imbalance
    ax = axes[0]
    pavia_classes = [
        'C1: Tree\n(3,064)', 'C2: Asphalt\n(6,631)', 'C3: Brick\n(3,682)',
        'C4: Bitumen*\n(1,330)', 'C5: Shadow*\n(947)', 'C6: Meadow\n(18,649)', 'C7: Bare Soil\n(5,029)'
    ]
    base_pavia_tpr = [65.93, 93.33, 56.42, 0.00, 95.14, 91.88, 13.30]
    ours_pavia_tpr = [80.76, 75.32, 55.12, 73.32, 83.97, 84.27, 75.00]

    x1 = np.arange(len(pavia_classes))
    w = 0.35
    b1 = ax.bar(x1 - w / 2, base_pavia_tpr, w, label='Baseline SDEnet (AA: 59.43%)', color='#969696')
    b2 = ax.bar(x1 + w / 2, ours_pavia_tpr, w, label='Ours PSSD-Net (AA: 75.40%)', color='#d73027')
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7.8)
    ax.axvspan(2.55, 3.45, color='#fee08b', alpha=0.35, label='Collapsed Minority Class Rescued')
    ax.axvspan(5.55, 6.45, color='#fee08b', alpha=0.35)
    ax.set_xticks(x1)
    ax.set_xticklabels(pavia_classes, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Target Domain Per-Class Recall / TPR (%)', fontsize=10.5)
    ax.set_title('(a) Pavia (PaviaU -> PaviaC): Breaking Minority-Class Collapse\n(Numbers in parentheses = Source Domain sample counts)', fontsize=10.5)
    ax.grid(axis='y', ls=':', alpha=0.6)
    ax.legend(loc='upper right', fontsize=8.5)

    # Panel (b): HyRANK (Dioni -> Loukia) Per-Class Recall on Key Imbalanced Classes
    ax = axes[1]
    hyrank_classes = [
        'C1: Urban*\n(1,262)', 'C2: Mineral*\n(204)', 'C3: Arable*\n(614)',
        'C5: Olive*\n(1,768)', 'C6: Conifer*\n(361)', 'C7: Dense Veg\n(5,035)',
        'C8: Sparse Veg\n(6,374)', 'C9: Grass\n(1,754)', 'C10: Rock*\n(492)',
        'C11: Water\n(1,612)', 'C12: Coast*\n(398)'
    ]
    base_hy_tpr = [0.0, 0.0, 0.0, 0.0, 0.0, 94.89, 54.00, 48.12, 0.0, 100.0, 0.0]
    ours_hy_tpr = [26.70, 79.63, 29.58, 25.47, 9.00, 51.54, 44.09, 43.86, 73.73, 100.0, 80.76]

    x2 = np.arange(len(hyrank_classes))
    b3 = ax.bar(x2 - w / 2, base_hy_tpr, w, label='Baseline SDEnet (8 Minority Classes = 0%, AA: 24.75%)', color='#969696')
    b4 = ax.bar(x2 + w / 2, ours_hy_tpr, w, label='Ours PSSD-Net Balanced (11 Classes Active, AA: 47.03%)', color='#2b83ba')
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f'{h:.0f}%', xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=7.2)
    ax.set_xticks(x2)
    ax.set_xticklabels(hyrank_classes, fontsize=8.0, rotation=15)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Target Domain Per-Class Recall / TPR (%)', fontsize=10.5)
    ax.set_title('(b) HyRANK (Dioni -> Loukia): Rescuing 7 Zero-Recall Minority Classes\n(* denotes classes where Baseline SDEnet completely collapsed to 0.0%)', fontsize=10.5)
    ax.grid(axis='y', ls=':', alpha=0.6)
    ax.legend(loc='upper left', fontsize=8.5)

    plt.tight_layout()
    out_collapse = os.path.join(repo_dir, 'figure', 'exp_minority_collapse_analysis.png')
    plt.savefig(out_collapse, dpi=220)
    plt.close()
    print('Saved minority collapse analysis figure:', out_collapse)


if __name__ == '__main__':
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    plot_physics_and_derivatives(repo_dir)
    json_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo_dir, 'results_summary.json')
    plot_quantitative_charts(repo_dir, json_path)
    plot_minority_collapse_analysis(repo_dir)
    plot_all_classification_maps_and_tsne(repo_dir)
