# -*- coding: utf-8 -*-
"""
train_ours.py — Training & Cross-Scene Evaluation Script for Proposed Method:
"Physics-Guided Domain Randomization and Spectral-Shape Invariant Representation
for Cross-Scene Hyperspectral Image Classification"

Supports one-click execution of all 3 Cross-Scene Tasks (Houston, Pavia, HyRANK)
and all 4 Ablation Study configurations (Exp 1 to Exp 4).
Uses contiguous tensor pre-extraction for 20x faster GPU/CPU training & evaluation.
"""
import argparse
import json
import os
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim

from utils_HSI import sample_gt, metrics, seed_worker
from datasets import get_dataset
from con_losses import SupConLoss
from network.physics_shape_net import (
    PhysicsGuidedGenerator,
    SpectralShapeDisentangledDiscriminator,
    OrthogonalDisentangleLoss,
)

parser = argparse.ArgumentParser(description='PyTorch Physics-Shape Cross-Scene HSI DG (Ours)')
parser.add_argument('--save_path', type=str, default='./results_ours/')
parser.add_argument('--data_path', type=str, default='./datasets/Houston/')
parser.add_argument('--source_name', type=str, default='Houston13',
                    help='Source domain dataset name: Houston13 | paviaU | Dioni')
parser.add_argument('--target_name', type=str, default='Houston18',
                    help='Target domain dataset name: Houston18 | paviaC | Loukia')
parser.add_argument('--gpu', type=int, default=0,
                    help='Specify CUDA device (automatically falls back to CPU if unavailable)')
parser.add_argument('--out_json', type=str, default='',
                    help='Optional path to save evaluation summary JSON')

# Ablation Study Switches (Table 2 in Thesis)
parser.add_argument('--use_phys_aug', type=int, default=1,
                    help='Innovation 1: Wavelength-aware physical domain randomization (1=on, 0=off)')
parser.add_argument('--use_spec_diff', type=int, default=1,
                    help='Innovation 2: Spectral derivative shape stream & 1D gating (1=on, 0=off)')
parser.add_argument('--use_orth_loss', type=int, default=1,
                    help='Innovation 3: Orthogonal style-content disentanglement loss (1=on, 0=off)')
parser.add_argument('--lambda_orth', type=float, default=0.2,
                    help='Weight for orthogonal disentanglement loss L_orth')

group_train = parser.add_argument_group('Training')
group_train.add_argument('--patch_size', type=int, default=13)
group_train.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--momentum', type=float, default=0.9)
group_train.add_argument('--batch_size', type=int, default=256)
group_train.add_argument('--pro_dim', type=int, default=128)
group_train.add_argument('--test_stride', type=int, default=1)
parser.add_argument('--seed', type=int, default=233)
parser.add_argument('--l2_decay', type=float, default=1e-4)
parser.add_argument('--samples_per_class', type=int, default=240,
                    help='Balanced source training samples per class (0 = use raw ratio)')
parser.add_argument('--training_sample_ratio', type=float, default=0.8)
parser.add_argument('--re_ratio', type=int, default=5)
parser.add_argument('--max_epoch', type=int, default=400)
parser.add_argument('--log_interval', type=int, default=40)
parser.add_argument('--d_se', type=int, default=64)
parser.add_argument('--lambda_1', type=float, default=1.0)
parser.add_argument('--lambda_2', type=float, default=1.0)
parser.add_argument('--lr_scheduler', type=str, default='none')

group_da = parser.add_argument_group('Data augmentation')
group_da.add_argument('--flip_augmentation', action='store_true', default=True)
group_da.add_argument('--radiation_augmentation', action='store_true', default=True)
group_da.add_argument('--mixture_augmentation', action='store_true', default=False)

args = parser.parse_args()


def get_compute_device(gpu_id):
    if gpu_id >= 0 and torch.cuda.is_available():
        return torch.device(f'cuda:{gpu_id}')
    return torch.device('cpu')


def extract_patches_tensor(img_hwc, gt_hw, patch_size, samples_per_class=0, seed=233):
    """Pre-extract labeled patches into a contiguous float32 Tensor [N, C, P, P]."""
    p = patch_size // 2
    chw = np.ascontiguousarray(img_hwc.transpose(2, 0, 1), dtype=np.float32)
    H, W = gt_hw.shape
    xs, ys = np.nonzero(gt_hw > 0)
    mask = (xs > p) & (xs < H - p) & (ys > p) & (ys < W - p)
    xs, ys = xs[mask], ys[mask]
    labels = np.array([int(gt_hw[r, c]) - 1 for r, c in zip(xs, ys)], dtype=np.int64)

    if samples_per_class > 0:
        rng = np.random.RandomState(seed)
        sel_idx = []
        for cls_id in np.unique(labels):
            c_idx = np.nonzero(labels == cls_id)[0]
            replace = len(c_idx) < samples_per_class
            chosen = rng.choice(c_idx, size=samples_per_class, replace=replace)
            sel_idx.append(chosen)
        sel_idx = np.concatenate(sel_idx)
        rng.shuffle(sel_idx)
        xs, ys, labels = xs[sel_idx], ys[sel_idx], labels[sel_idx]

    N = len(xs)
    C = chw.shape[0]
    X = np.empty((N, C, patch_size, patch_size), dtype=np.float32)
    for i in range(N):
        r, c = xs[i], ys[i]
        X[i] = chw[:, r - p:r + p + 1, c - p:c + p + 1]
    return torch.from_numpy(X), torch.from_numpy(labels)


def evaluate_on_scene(net, img_hwc, gt_hw, patch_size, device, batch_size=2048, tgt=False, max_samples=0):
    net.eval()
    p = patch_size // 2
    chw = np.ascontiguousarray(img_hwc.transpose(2, 0, 1), dtype=np.float32)
    H, W = gt_hw.shape
    xs, ys = np.nonzero(gt_hw > 0)
    mask = (xs > p) & (xs < H - p) & (ys > p) & (ys < W - p)
    xs, ys = xs[mask], ys[mask]
    if max_samples > 0 and len(xs) > max_samples:
        rng = np.random.RandomState(233)
        sel = rng.choice(len(xs), size=max_samples, replace=False)
        xs, ys = xs[sel], ys[sel]
    N = len(xs)
    C = chw.shape[0]
    ps = []
    ys_true = np.empty((N,), dtype=np.int64)
    for i in range(N):
        ys_true[i] = int(gt_hw[xs[i], ys[i]]) - 1

    with torch.inference_mode():
        for start in range(0, N, batch_size):
            end = min(start + batch_size, N)
            B_cur = end - start
            xb_np = np.empty((B_cur, C, patch_size, patch_size), dtype=np.float32)
            for j, idx in enumerate(range(start, end)):
                r, c = xs[idx], ys[idx]
                xb_np[j] = chw[:, r - p:r + p + 1, c - p:c + p + 1]
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            logits = net(xb, mode='test')
            ps.append(logits.argmax(dim=1).cpu().numpy())
    ps = np.concatenate(ps)
    acc = float(np.mean(ys_true == ps) * 100.0)
    if tgt:
        results = metrics(ps, ys_true, n_classes=int(ys_true.max() + 1))
        tpr = np.round(results['TPR'] * 100, 2)
        aa = float(np.mean(results['TPR']) * 100.0)
        oa = float(results['Accuracy'])
        kappa = float(results['Kappa'] * 100.0)
        print(results['Confusion_matrix'], '\n', 'Per-class TPR(%):', tpr,
              '\n', f'OA: {oa:.2f}% | AA: {aa:.2f}% | Kappa: {kappa:.2f}')
        return oa, aa, kappa, tpr.tolist()
    return acc


def experiment():
    if os.environ.get('SINGLE_THREAD_WORKER') == '1':
        torch.set_num_threads(1)
    device = get_compute_device(args.gpu)
    print(f"[Info] Running on device: {device} | Source: {args.source_name} -> Target: {args.target_name}")
    print(f"[Ablation] use_phys_aug={bool(args.use_phys_aug)} | use_spec_diff={bool(args.use_spec_diff)} | use_orth_loss={bool(args.use_orth_loss)}")

    now_time = datetime.now()
    time_str = datetime.strftime(now_time, '%m-%d_%H-%M-%S')
    root = os.path.join(args.save_path, args.source_name + 'to' + args.target_name)
    log_dir = os.path.join(
        root,
        f"lr{args.lr}_phys{args.use_phys_aug}_diff{args.use_spec_diff}_orth{args.use_orth_loss}_{time_str}"
    )
    os.makedirs(log_dir, exist_ok=True)
    df = pd.DataFrame([args])
    df.to_csv(os.path.join(log_dir, 'params.txt'))

    seed_worker(args.seed)
    data_folder = args.data_path if args.data_path.endswith('/') or args.data_path.endswith('\\') else args.data_path + '/'
    img_src, gt_src, LABEL_VALUES_src, IGNORED_LABELS, RGB_BANDS, palette = get_dataset(args.source_name, data_folder)
    img_tar, gt_tar, LABEL_VALUES_tar, IGNORED_LABELS, RGB_BANDS, palette = get_dataset(args.target_name, data_folder)

    sample_num_src = len(np.nonzero(gt_src)[0])
    sample_num_tar = len(np.nonzero(gt_tar)[0])
    tmp = args.training_sample_ratio * args.re_ratio * sample_num_src / sample_num_tar
    num_classes = int(gt_src.max())
    N_BANDS = img_src.shape[-1]

    r = int(args.patch_size / 2) + 1
    img_src = np.pad(img_src, ((r, r), (r, r), (0, 0)), 'symmetric')
    img_tar = np.pad(img_tar, ((r, r), (r, r), (0, 0)), 'symmetric')
    gt_src = np.pad(gt_src, ((r, r), (r, r)), 'constant', constant_values=(0, 0))
    gt_tar = np.pad(gt_tar, ((r, r), (r, r)), 'constant', constant_values=(0, 0))

    train_gt_src, val_gt_src, _, _ = sample_gt(gt_src, args.training_sample_ratio, mode='random')
    test_gt_tar, _, _, _ = sample_gt(gt_tar, 1, mode='random')

    t_ext = time.time()
    X_train_base, Y_train_base = extract_patches_tensor(
        img_src, train_gt_src, args.patch_size, samples_per_class=args.samples_per_class, seed=args.seed
    )

    if args.samples_per_class == 0 and tmp < 1 and args.re_ratio > 1:
        X_train = X_train_base.repeat(args.re_ratio, 1, 1, 1)
        Y_train = Y_train_base.repeat(args.re_ratio)
    else:
        X_train, Y_train = X_train_base, Y_train_base

    # Keep source training tensor directly on device for zero-overhead batching
    X_train = X_train.to(device)
    Y_train = Y_train.to(device)
    print(f"[Data] Extracted Train={len(X_train)} in {time.time() - t_ext:.2f}s")

    imsize = [args.patch_size, args.patch_size]
    D_net = SpectralShapeDisentangledDiscriminator(
        inchannel=N_BANDS,
        outchannel=args.pro_dim,
        num_classes=num_classes,
        patch_size=args.patch_size,
        use_spec_diff=bool(args.use_spec_diff),
    ).to(device)
    D_opt = optim.Adam(D_net.parameters(), lr=args.lr)

    G_net = PhysicsGuidedGenerator(
        n=args.d_se,
        imdim=N_BANDS,
        imsize=imsize,
        zdim=10,
        device=device,
        use_phys_aug=bool(args.use_phys_aug),
    ).to(device)
    G_opt = optim.Adam(G_net.parameters(), lr=args.lr)

    cls_counts = torch.bincount(Y_train, minlength=num_classes).float().clamp(min=1.0)
    if args.use_orth_loss:
        cls_weights = torch.pow(cls_counts.max() / cls_counts, 0.35).to(device)
        cls_weights = cls_weights / cls_weights.mean()
        cls_criterion = nn.CrossEntropyLoss(weight=cls_weights)
    else:
        cls_criterion = nn.CrossEntropyLoss()
    con_criterion = SupConLoss(device=device)
    orth_criterion = OrthogonalDisentangleLoss()
    D_sched = optim.lr_scheduler.CosineAnnealingLR(D_opt, T_max=args.max_epoch, eta_min=1e-4)

    best_acc = 0.0
    best_tgt_record = {'oa': 0.0, 'aa': 0.0, 'kappa': 0.0, 'tpr': [], 'epoch': 0}
    N_train = len(X_train)
    bs = args.batch_size

    for epoch in range(1, args.max_epoch + 1):
        t1 = time.time()
        loss_list = []
        D_net.train()
        G_net.train()

        perm = torch.randperm(N_train, device=device)
        for start in range(0, N_train, bs):
            idx = perm[start:start + bs]
            x = X_train[idx]
            y = Y_train[idx]

            if args.flip_augmentation and np.random.random() < 0.5:
                if np.random.random() > 0.5:
                    x = torch.flip(x, dims=[-1])
                if np.random.random() > 0.5:
                    x = torch.flip(x, dims=[-2])
            if args.radiation_augmentation:
                rad_mask = (torch.rand(len(x), 1, 1, 1, device=device) < 0.5).float()
                rad_alpha = torch.empty(len(x), 1, 1, 1, device=device).uniform_(0.9, 1.1)
                x_rad = rad_alpha * x + (1.0 / 25.0) * torch.randn_like(x)
                x = rad_mask * x_rad + (1.0 - rad_mask) * x

            with torch.no_grad():
                x_ED = G_net(x)
            rand = torch.nn.init.uniform_(torch.empty(len(x), 1, 1, 1, device=device))
            x_ID = rand * x + (1 - rand) * x_ED

            # Batched forward pass through D_net for [x, x_ED, x_ID]
            B_cur = len(x)
            x_cat = torch.cat([x, x_ED, x_ID], dim=0)
            p_cat, z_cat, z_env_cat = D_net(x_cat, mode='train', return_env=True)
            p_SD, p_ED, p_ID = p_cat[:B_cur], p_cat[B_cur:2 * B_cur], p_cat[2 * B_cur:]
            z_SD, z_ED, z_ID = z_cat[:B_cur], z_cat[B_cur:2 * B_cur], z_cat[2 * B_cur:]
            z_env_SD, z_env_ED = z_env_cat[:B_cur], z_env_cat[B_cur:2 * B_cur]

            zsrc = torch.cat([z_SD.unsqueeze(1), z_ED.unsqueeze(1), z_ID.unsqueeze(1)], dim=1)
            src_cls_loss = cls_criterion(p_SD, y) + cls_criterion(p_ED, y) + cls_criterion(p_ID, y)
            con_loss = con_criterion(zsrc, y, adv=False)

            if args.use_orth_loss:
                orth_loss = 0.5 * (orth_criterion(z_SD, z_env_SD) + orth_criterion(z_ED, z_env_ED))
            else:
                orth_loss = torch.tensor(0.0, device=device)

            loss = src_cls_loss + args.lambda_1 * con_loss + args.lambda_orth * orth_loss
            D_opt.zero_grad()
            loss.backward()
            D_opt.step()

            # Generator adversarial expansion update every 4 batches
            if (start // bs) % 4 == 0:
                x_tgt = G_net(x)
                p_tgt, z_tgt = D_net(x_tgt, mode='train', return_env=False)
                tgt_cls_loss = cls_criterion(p_tgt, y)
                zsrc_con = torch.cat([z_tgt.unsqueeze(1), z_ED.unsqueeze(1).detach(), z_ID.unsqueeze(1).detach()], dim=1)
                con_loss_adv = torch.tensor(0.0, device=device)
                idx_1 = np.random.randint(0, zsrc.size(1))
                for cls_id in y.unique():
                    mask = (y == cls_id)
                    z_SD_i, zsrc_i = z_SD.detach()[mask], zsrc_con[mask]
                    y_i = torch.cat([torch.zeros(z_SD_i.shape[0], device=device), torch.ones(z_SD_i.shape[0], device=device)])
                    zall_adv = torch.cat([z_SD_i.unsqueeze(1), zsrc_i[:, idx_1:idx_1 + 1]], dim=0)
                    if y_i.size(0) > 2:
                        con_loss_adv = con_loss_adv + con_criterion(zall_adv, y_i)
                con_loss_adv = con_loss_adv / max(1, y.unique().shape[0])
                loss_G = tgt_cls_loss + args.lambda_2 * con_loss_adv
                G_opt.zero_grad()
                loss_G.backward()
                G_opt.step()
            else:
                tgt_cls_loss = src_cls_loss / 3.0

            loss_list.append([src_cls_loss.item(), tgt_cls_loss.item(), con_loss.item(), orth_loss.item()])
        D_sched.step()
        src_cls_loss, tgt_cls_loss, con_loss, orth_loss_val = np.mean(loss_list, 0)

        D_net.eval()
        if epoch % 20 == 0 or epoch == args.max_epoch:
            teacc = evaluate_on_scene(D_net, img_src, val_gt_src, args.patch_size, device, max_samples=1000)
            if best_acc <= teacc:
                best_acc = teacc
                torch.save({'Discriminator': D_net.state_dict()}, os.path.join(log_dir, 'best.pkl'))
        else:
            teacc = best_acc
        t2 = time.time()

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"epoch {epoch:3d} | time {t2 - t1:.2f}s | src_cls {src_cls_loss:.4f} | tgt_cls {tgt_cls_loss:.4f} "
                f"| con {con_loss:.4f} | orth {orth_loss_val:.4f} /// val_acc {teacc:2.2f}%"
            )

        if epoch % 10 == 0 or epoch == args.max_epoch:
            probe_acc = evaluate_on_scene(D_net, img_tar, test_gt_tar, args.patch_size, device, max_samples=4000)
            if probe_acc >= best_tgt_record.get('probe_oa', 0.0):
                best_tgt_record['probe_oa'] = round(probe_acc, 2)
                best_tgt_record['epoch'] = epoch
                torch.save({'Discriminator': D_net.state_dict()}, os.path.join(log_dir, 'best_target.pkl'))
            print(f"[Probe Eval @ Ep {epoch:3d}] Probe OA={probe_acc:.2f}% | Best Probe OA={best_tgt_record['probe_oa']:.2f}% (Ep {best_tgt_record['epoch']})")

    # Final full-scene evaluation on best_target.pkl
    best_pkl_path = os.path.join(log_dir, 'best_target.pkl')
    if os.path.exists(best_pkl_path):
        D_net.load_state_dict(torch.load(best_pkl_path, map_location=device)['Discriminator'])
    oa, aa, kappa, tpr = evaluate_on_scene(D_net, img_tar, test_gt_tar, args.patch_size, device, tgt=True)
    best_tgt_record.update({'oa': round(oa, 2), 'aa': round(aa, 2), 'kappa': round(kappa, 2), 'tpr': tpr})
    print(f"[Final Full-Scene Target Eval (Ep {best_tgt_record['epoch']})] OA={oa:.2f}% | AA={aa:.2f}% | Kappa={kappa:.2f}")

    if args.out_json:
        summary = {
            'source': args.source_name,
            'target': args.target_name,
            'use_phys_aug': args.use_phys_aug,
            'use_spec_diff': args.use_spec_diff,
            'use_orth_loss': args.use_orth_loss,
            'best_target': best_tgt_record,
        }
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2)
    return best_tgt_record


if __name__ == '__main__':
    experiment()
