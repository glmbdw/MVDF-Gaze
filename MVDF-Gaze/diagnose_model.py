"""
L2CS-Net (MV-FDA + CFAF) inference diagnostics
==============================================
Inference only (torch.no_grad): no training, no gradients needed.

Two modes:
  Mode A -- image dir only: feature diagnostics (energy ratio, cosine, mask_detail
            stats); no labels needed.
  Mode B -- dataset + labels: mode A plus the ablation angular error with nongaze
            switched off.

Usage:
  # Mode A: feature diagnostics only
  python diagnose_model.py \
      --snapshot output/snapshots/L2CS-gaze360-xxx/_epoch_79.pkl \
      --input_dir /path/to/test/faces \
      --arch ResNet50 --bins 90

  # Mode B: full Gaze360 diagnostics + ablation
  python diagnose_model.py \
      --snapshot output/snapshots/L2CS-gaze360-xxx/_epoch_79.pkl \
      --dataset gaze360 \
      --image_dir /home/wzw/gaze-dataset/Gaze360/Image \
      --label_dir /home/wzw/gaze-dataset/Gaze360/Label/test.label \
      --arch ResNet50 --bins 90

  # Mode B: MPIIFaceGaze
  python diagnose_model.py \
      --snapshot .../fold0/_epoch_60.pkl \
      --dataset mpiigaze \
      --image_dir /path/to/MPIIFaceGaze/Image \
      --label_dir /path/to/MPIIFaceGaze/Label \
      --arch ResNet50 --bins 28
"""

import os
import sys
import argparse
import glob
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from torch.utils.data import DataLoader

# make the sibling l2cs package importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from l2cs import MVDFGaze, select_device, getArch, Gaze360, Mpiigaze, compute_angular_error


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------
def load_model(snapshot, arch, bins, device):
    model = getArch(arch, bins)
    state_dict = torch.load(snapshot, map_location='cpu', weights_only=False)

    # strip the "module." prefix left by DataParallel checkpoints
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}

    # load only shape-matching parameters (tolerates small architecture edits)
    model_dict = model.state_dict()
    filtered = {k: v for k, v in state_dict.items()
                if k in model_dict and model_dict[k].shape == v.shape}
    model_dict.update(filtered)
    model.load_state_dict(model_dict)
    print(f'[load] checkpoint: {snapshot}')
    print(f'[load] matched {len(filtered)}/{len(model_dict)} parameters')

    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# feature diagnostics (one forward pass is enough)
# ---------------------------------------------------------------------------
class FeatureStats:
    """Accumulate feature statistics over batches."""
    def __init__(self):
        self.energy_detail = []
        self.energy_global = []
        self.cos_sim = []
        self.mask_mean = []
        self.mask_std = []
        self.mask_bin_lo = []   # mask_detail < 0.2
        self.mask_bin_mid = []  # 0.2 <= mask_detail <= 0.8
        self.mask_bin_hi = []   # mask_detail > 0.8
        self.cfaf_mean = []

    def update(self, f_detail, f_global, mask_detail, gate):
        with torch.no_grad():
            # energy (Frobenius norm)
            self.energy_detail.append(f_detail.norm().item())
            self.energy_global.append(f_global.norm().item())

            # per-channel cosine over the spatial dims, then mean of |cos|
            B, C, H, W = f_detail.shape
            fg = f_detail.view(B, C, -1)
            fn = f_global.view(B, C, -1)
            cos = F.cosine_similarity(fg, fn, dim=2)  # (B, C)
            self.cos_sim.append(cos.abs().mean().item())

            # mask_detail stats
            self.mask_mean.append(mask_detail.mean().item())
            self.mask_std.append(mask_detail.std().item())
            total = mask_detail.numel()
            self.mask_bin_lo.append((mask_detail < 0.2).float().mean().item())
            self.mask_bin_mid.append(((mask_detail >= 0.2) & (mask_detail <= 0.8)).float().mean().item())
            self.mask_bin_hi.append((mask_detail > 0.8).float().mean().item())

            # gate stats
            self.cfaf_mean.append(gate.mean().item())

    def summary(self):
        def avg(lst):
            return float(np.mean(lst)) if lst else float('nan')

        eg = avg(self.energy_detail)
        en = avg(self.energy_global)
        ratio = en / (eg + 1e-8)

        print('\n' + '=' * 60)
        print('  feature diagnostics (inference, no gradients)')
        print('=' * 60)
        print(f'  ||f_detail||    (Frobenius)   = {eg:.4f}')
        print(f'  ||f_global|| (Frobenius)   = {en:.4f}')
        print(f'  energy ratio En/Eg          = {ratio:.4f}')
        print(f'  cosine |cos|(f_detail,f_global)= {avg(self.cos_sim):.4f}')
        print(f'  M_D mean / std               = {avg(self.mask_mean):.4f} / {avg(self.mask_std):.4f}')
        print(f'  M_D share  <0.2 / 0.2~0.8 / >0.8 = '
              f'{avg(self.mask_bin_lo):.3f} / {avg(self.mask_bin_mid):.3f} / {avg(self.mask_bin_hi):.3f}')
        print(f'  gate mean             = {avg(self.cfaf_mean):.4f}')
        print('=' * 60)

        # automatic reading
        print('\n[reading]')
        if ratio < 0.05:
            print('  ⚠  energy ratio ~ 0 -> global branch collapsed (near all-zero); '
                  'the orthogonality loss may be fooled by zero vectors.')
        elif ratio < 0.2:
            print('  ⚠  energy ratio low -> global energy far below detail; decoupling may be weak.')
        elif ratio > 0.8:
            print('  ⚠  energy ratio near 1 -> comparable energy in both branches, possibly a '
                  'M_D~0.5 soft split (check M_D.std).')
        else:
            print('  ✓  energy ratio in a sane range; both branches carry real energy.')

        if avg(self.mask_std) < 0.05:
            print('  ⚠  M_D.std tiny -> mask almost constant; no spatial/channel split.')
        elif avg(self.mask_bin_hi) > 0.6 or avg(self.mask_bin_lo) > 0.6:
            print('  ✓  M_D clearly bimodal -> the mask performs a hard split.')
        else:
            print('  ·  M_D softly distributed -> the mask performs smooth weighting.')

        if avg(self.cos_sim) > 0.3:
            print('  ⚠  cosine high -> the two branches stay linearly correlated; '
                  'the orthogonality constraint is not biting.')
        elif avg(self.cos_sim) < 0.1:
            print('  ✓  cosine low -> the two spatial patterns are nearly orthogonal.')

        return ratio


# ---------------------------------------------------------------------------
# mode A: image dir -> feature diagnostics only
# ---------------------------------------------------------------------------
def diagnose_from_images(model, input_dir, device, ext_list=('jpg', 'jpeg', 'png', 'bmp')):
    transform = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    paths = []
    for ext in ext_list:
        paths.extend(glob.glob(os.path.join(input_dir, f'*.{ext}')))
        paths.extend(glob.glob(os.path.join(input_dir, f'*.{ext.upper()}')))
    paths = sorted(set(paths))

    if not paths:
        print(f'[error] no images found under {input_dir}')
        return

    print(f'[mode A] found {len(paths)} images, running one by one...')
    stats = FeatureStats()

    for i, p in enumerate(paths, 1):
        img = Image.open(p).convert('RGB')
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            _, _, mask_detail, gate, f_detail, f_global, _, _ = model(x)
        stats.update(f_detail, f_global, mask_detail, gate)
        if i % 50 == 0:
            print(f'  processed {i}/{len(paths)}')

    stats.summary()
    print('\n[note] no labels in this mode, so no angular-error ablation. '
          'Use mode B (--dataset) for that.')


# ---------------------------------------------------------------------------
# mode B: dataset -> feature diagnostics + ablation angular error
# ---------------------------------------------------------------------------
def diagnose_from_dataset(model, args, device):
    if args.dataset == 'gaze360':
        bins, bin_width, angle = 90, 4, 180
        dataset = Gaze360(args.label_dir, args.image_dir,
                          _get_transform(), 180, 4)
    elif args.dataset in ('mpiigaze', 'mpiifacegaze'):
        bins, bin_width, angle = 28, 3, 42
        folder = sorted(os.listdir(args.label_dir))
        label_paths = [os.path.join(args.label_dir, f) for f in folder
                       if os.path.isfile(os.path.join(args.label_dir, f))]
        # MPII uses fold 0 by default; add an argument to diagnose another fold
        dataset = Mpiigaze(label_paths, args.image_dir,
                           _get_transform(), True, 42, 0)
    else:
        raise ValueError(f'unsupported dataset: {args.dataset}')

    # override with the user-specified bins when it differs from the dataset default
    bins = args.bins if args.bins else bins

    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=4, pin_memory=True)

    idx_tensor = torch.arange(bins, dtype=torch.float32).to(device)
    softmax = nn.Softmax(dim=1).to(device)

    stats = FeatureStats()
    err_fused_list = []
    err_only_list = []

    print(f'[mode B] dataset={args.dataset}, samples={len(dataset)}, bins={bins}')
    print('[mode B] running inference...')

    for i, (images, labels_binned, cont_labels, names) in enumerate(loader, 1):
        images = images.to(device)
        cont_labels = cont_labels.to(device).float()  # (N,2) in degrees

        with torch.no_grad():
            (pre_pitch, pre_yaw, mask_detail, gate,
             f_detail, f_global,
             pre_pitch_only, pre_yaw_only) = model(images)

        stats.update(f_detail, f_global, mask_detail, gate)

        # ---- continuous angle predictions (degrees) ----
        def to_degrees(logits):
            return torch.sum(softmax(logits) * idx_tensor, dim=1) * bin_width - angle

        pitch_fused = to_degrees(pre_pitch)
        yaw_fused = to_degrees(pre_yaw)
        pitch_logits_detail = to_degrees(pre_pitch_only)
        yaw_logits_detail = to_degrees(pre_yaw_only)

        # to radians -> (N,2)
        pred_fused = torch.stack([pitch_fused, yaw_fused], dim=1) * math.pi / 180
        pred_only = torch.stack([pitch_logits_detail, yaw_logits_detail], dim=1) * math.pi / 180
        gt = cont_labels * math.pi / 180

        # angular error (degrees)
        err_fused = compute_angular_error(pred_fused, gt).item()
        err_only = compute_angular_error(pred_only, gt).item()
        err_fused_list.append(err_fused)
        err_only_list.append(err_only)

        if i % 50 == 0:
            print(f'  batch {i}/{len(loader)}  '
                  f'fused={err_fused:.2f}°  gaze-only={err_only:.2f}°')

    # ---- summary ----
    stats.summary()

    mean_fused = float(np.mean(err_fused_list))
    mean_only = float(np.mean(err_only_list))
    delta = mean_fused - mean_only

    print('\n' + '=' * 60)
    print('  ablation: nongaze off (f_detail only) vs full model')
    print('=' * 60)
    print(f'  full model (fused)     angular error = {mean_fused:.3f}°')
    print(f'  f_detail only (only)   angular error = {mean_only:.3f}°')
    print(f'  delta (fused - only)  = {delta:+.3f}°')
    print('=' * 60)

    print('\n[reading]')
    if delta < -0.1:
        print('  ✓  nongaze really helps: the error rises clearly once it is off.')
    elif abs(delta) <= 0.1:
        print('  ⚠  delta within noise -> nongaze barely contributes; CFAF may be dead weight.')
    else:
        print('  ⚠  switching the global branch off helps -> nongaze adds noise; '
              'check gamma and the gate.')


def _get_transform():
    return transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='MVDF-Gaze MV-FDA/CFAF inference diagnostics')
    parser.add_argument('--snapshot', required=True, help='Path to the model weights (.pkl)')
    parser.add_argument('--arch', default='ResNet50')
    parser.add_argument('--bins', type=int, default=90,
                        help='Gaze360=90, MPIIFaceGaze=28')
    parser.add_argument('--gpu', default='0', help='GPU id, or cpu')
    parser.add_argument('--batch_size', type=int, default=32)

    # mode A
    parser.add_argument('--input_dir', default='',
                        help='Image dir (mode A, no labels needed)')
    # mode B
    parser.add_argument('--dataset', default='',
                        choices=['', 'gaze360', 'mpiigaze', 'mpiifacegaze'],
                        help='Dataset type (mode B, labels required)')
    parser.add_argument('--image_dir', default='', help='Dataset image root')
    parser.add_argument('--label_dir', default='',
                        help='Gaze360: .label file path; MPII: label folder')

    args = parser.parse_args()

    device = select_device(args.gpu, batch_size=args.batch_size)
    model = load_model(args.snapshot, args.arch, args.bins, device)

    if args.dataset:
        if not (args.image_dir and args.label_dir):
            parser.error('mode B needs --image_dir and --label_dir')
        diagnose_from_dataset(model, args, device)
    elif args.input_dir:
        diagnose_from_images(model, args.input_dir, device)
    else:
        parser.error('specify --input_dir (mode A) or --dataset (mode B)')


if __name__ == '__main__':
    main()
