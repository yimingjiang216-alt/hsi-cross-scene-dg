# -*- coding: utf-8 -*-
"""
plot_results.py — Generate Publication-Grade Figures for Thesis & README:
1. figure/exp_physics_spectra.png:
   Visualizes real hyperspectral reflectance curves (Healthy Grass vs Stressed Grass in Houston,
   Fruit Trees vs Olive Groves in HyRANK), wavelength-dependent physical domain randomization
   (Rayleigh scattering + solar illumination scaling), and 1st/2nd-order spectral derivatives
   demonstrating illumination invariance.
2. figure/exp_ablation_houston.png:
   Bar & line chart of the 4 Ablation Study stages (Exp 1 -> Exp 2 -> Exp 3 -> Exp 4).
3. figure/exp_three_scenes_comparison.png:
   Grouped comparison across all 3 Cross-Scene tasks (HyRANK, Houston, Pavia).
"""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'pylibs'))
sys.path.insert(0, os.path.dirname(__file__))
from datasets import get_dataset

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_physics_and_derivatives(repo_dir):
    houston_dir = os.path.join(repo_dir, 'datasets', 'Houston') + '/'
    img_s, gt_s, _, _, _, _ = get_dataset('Houston13', houston_dir)
    img_t, gt_t, _, _, _, _ = get_dataset('Houston18', houston_dir)

    # Extract mean spectra of Class 1 (Healthy Grass) in Source (2013) vs Target (2018)
    spec_src_grass = img_s[gt_s == 1].mean(axis=0)
    spec_tgt_grass = img_t[gt_t == 1].mean(axis=0)
    bands = np.linspace(380, 1050, len(spec_src_grass))
    lam_norm = np.linspace(0.25, 1.0, len(spec_src_grass))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=220)

    # Panel (a): Cross-Scene Spectral Shift & Physics-Guided Randomization Envelope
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
    ax.set_title('(a) Cross-Scene Spectral Shift & Physical Randomization', fontsize=11, fontweight='bold')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalized Reflectance')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper left')

    # Panel (b): First-Order Spectral Derivative (Slope dX/d\lambda)
    ax = axes[1]
    dx1_src = np.diff(spec_src_grass, n=1, append=spec_src_grass[-1])
    dx1_tgt = np.diff(spec_tgt_grass, n=1, append=spec_tgt_grass[-1])
    ax.plot(bands, dx1_src / (np.linalg.norm(dx1_src) + 1e-6), color='#1b7837', lw=2.0, label='Source 1st Derivative (Slope)')
    ax.plot(bands, dx1_tgt / (np.linalg.norm(dx1_tgt) + 1e-6), color='#d73027', lw=2.0, ls='--', label='Target 1st Derivative (Slope)')
    ax.axvspan(680, 750, color='#fee08b', alpha=0.35, label='Red-Edge Invariant Peak (~710nm)')
    ax.set_title('(b) 1st-Order Spectral Derivative (Slope Invariance)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Normalized 1st Derivative')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8.5, loc='upper left')

    # Panel (c): Second-Order Spectral Derivative (Curvature d^2X/d\lambda^2)
    ax = axes[2]
    dx2_src = np.diff(spec_src_grass, n=2, append=[spec_src_grass[-1], spec_src_grass[-1]])
    dx2_tgt = np.diff(spec_tgt_grass, n=2, append=[spec_tgt_grass[-1], spec_tgt_grass[-1]])
    ax.plot(bands, dx2_src / (np.linalg.norm(dx2_src) + 1e-6), color='#1b7837', lw=2.0, label='Source 2nd Derivative (Curvature)')
    ax.plot(bands, dx2_tgt / (np.linalg.norm(dx2_tgt) + 1e-6), color='#d73027', lw=2.0, ls='--', label='Target 2nd Derivative (Curvature)')
    ax.set_title('(c) 2nd-Order Derivative (Absorption Valley Curvature)', fontsize=11, fontweight='bold')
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

    # 1. Ablation Study Chart on Houston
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
        b3 = ax.bar(x + width, kappas, width, label='Kappa (×100)', color='#fdae61')

        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f'{h:.2f}', xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8.5, fontweight='bold')

        ax.set_ylabel('Accuracy / Metric (%)', fontsize=11)
        ax.set_title('Ablation Study on Cross-Scene Houston (Houston 2013 → Houston 2018)', fontsize=12, fontweight='bold')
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

    # 2. Three Scenes Baseline vs Ours Comparison
    scene_pairs = [
        ('Houston_Exp1_Baseline', 'Houston_Exp4_OursFull', 'Houston\n(2013 → 2018)'),
        ('Pavia_Baseline', 'Pavia_OursFull', 'Pavia\n(University → Center)'),
        ('HyRANK_Baseline', 'HyRANK_OursFull', 'HyRANK Agricultural\n(Dioni → Loukia)'),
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
                            xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=9, fontweight='bold')

        ax.set_ylabel('Target Domain Overall Accuracy (OA %)', fontsize=11)
        ax.set_title('Cross-Scene Classification Performance Across Three Benchmark Scenarios', fontsize=11.5, fontweight='bold')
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


if __name__ == '__main__':
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    plot_physics_and_derivatives(repo_dir)
    json_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo_dir, 'results_ours', 'all_results.json')
    plot_quantitative_charts(repo_dir, json_path)
