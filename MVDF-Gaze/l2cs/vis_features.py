# -*- coding: utf-8 -*-
"""Feature-activation visualisation for MVDF-Gaze (Fig. 5 of the paper).

Two entry points:

* :func:`visualize_decoupling_mask`   -- the MV-FDA decoupling mask M_D
* :func:`visualize_multiview_features` -- the three views F_D / F_G / F_MV

Both reuse the real :class:`MVDFGaze` model (imported below) instead of
duplicating the architecture.
"""

import os
import glob

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision
from torchvision import transforms

from .mvdf_gaze import MVDFGaze


def getArch_weights(arch, bins):
    if arch == 'ResNet18':
        model = MVDFGaze(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], bins)
        pre_url = 'https://download.pytorch.org/models/resnet18-5c106cde.pth'
    elif arch == 'ResNet34':
        model = MVDFGaze(torchvision.models.resnet.BasicBlock, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet34-333f7ec4.pth'
    elif arch == 'ResNet101':
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 23, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet101-5d3b4d8f.pth'
    elif arch == 'ResNet152':
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 8, 36, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet152-b121ed2d.pth'
    else:
        if arch != 'ResNet50':
            print('Warning: arch not recognized, using ResNet50.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'
    return model, pre_url


# ================== Visualization ==================
def visualize_decoupling_mask(model, image_path, device='cuda', save_path='decoupling_mask_vis.png'):
    """Visualize the MVFDA decoupling mask M_D and save it to save_path."""
    transform = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img_pil = Image.open(image_path).convert('RGB')
    orig_img = np.array(img_pil.resize((448, 448)))   # (448,448,3) uint8

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        mask_detail = outputs[2]                        # M_D: [1, C, 14, 14]; outputs[4] is F_D, not the mask

    attn_map = mask_detail.mean(dim=1).squeeze(0).cpu().numpy()   # [14,14]
    attn_map = cv2.resize(attn_map, (orig_img.shape[1], orig_img.shape[0]),
                          interpolation=cv2.INTER_LINEAR)
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * attn_map), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(orig_img, 0.6, heatmap, 0.4, 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(orig_img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(attn_map, cmap='jet')
    axes[1].set_title('Decoupling mask M_D (mean over channels)')
    axes[1].axis('off')

    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved decoupling mask to {save_path}")

    return attn_map, overlay


def feature_to_heatmap(feat, target_hw):
    """Map a [1,C,H,W] feature to a min-max normalized [0,1] map and a JET RGB image."""
    attn = feat.mean(dim=1).squeeze(0).detach().cpu().numpy()
    attn = cv2.resize(attn, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
    heat = cv2.applyColorMap(np.uint8(255 * attn), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    return attn, heat


def visualize_multiview_features(model, image_path, device='cuda', save_path='multiview_vis.png'):
    """Visualize F_D (periocular detail), F_G (global eye) and F_MV (fused).

    F_MV = lam * (F_G * M_F) + F_D, recomputed from the returned tensors so
    mvdf_gaze.py and the checkpoint stay untouched.
    """
    transform = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    img_pil = Image.open(image_path).convert('RGB')
    orig_img = np.array(img_pil.resize((448, 448)))
    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)

    # outputs: 0 pitch, 1 yaw, 2 M_D, 3 M_F, 4 F_D, 5 F_G, ...
    M_F = outputs[3]
    F_D = outputs[4]
    F_G = outputs[5]

    # Unwrap DataParallel
    base = model.module if isinstance(model, nn.DataParallel) else model
    lam = base.gate.lam.detach()
    F_MV = lam * (F_G * M_F) + F_D   # same as f_fused in forward

    delta = F_MV - F_D   # = lam * (F_G * M_F), the term CFAF actually adds

    # ---- Diagnostics: coding bug vs. tiny addend masked by normalization ----
    e_d = (F_D ** 2).mean().item()
    e_add = (delta ** 2).mean().item()
    print(f"  [diag] lambda={lam.item():.4f} | M_F max={M_F.max().item():.4f} mean={M_F.mean().item():.4f}")
    print(f"  [diag] energy F_D={e_d:.6f} added={e_add:.6f} added/F_D={e_add / (e_d + 1e-12):.4f}")
    print(f"  [diag] ||F_MV-F_D||/||F_D||={delta.norm().item() / (F_D.norm().item() + 1e-12):.4f}")

    items = [
        ('F_D  (periocular detail)', F_D),
        ('F_G  (global eye)',        F_G),
        ('F_MV (fused)',             F_MV),
        ('Added: F_MV-F_D',          delta.abs()),
    ]

    h, w = orig_img.shape[:2]
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))

    # First column: same original on both rows
    axes[0, 0].imshow(orig_img); axes[0, 0].set_title('Original'); axes[0, 0].axis('off')
    axes[1, 0].imshow(orig_img); axes[1, 0].set_title('Original'); axes[1, 0].axis('off')

    for col, (title, feat) in enumerate(items, start=1):
        attn, heat = feature_to_heatmap(feat, (h, w))
        overlay = cv2.addWeighted(orig_img, 0.6, heat, 0.4, 0)
        axes[0, col].imshow(overlay); axes[0, col].set_title(title); axes[0, col].axis('off')
        axes[1, col].imshow(attn, cmap='jet'); axes[1, col].set_title(title + ' (heatmap)'); axes[1, col].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"Saved multiview heatmaps to {save_path}")


# ================== Main entry point ==================
if __name__ == '__main__':
    import argparse
    import glob

    parser = argparse.ArgumentParser(description='Batch visualise the decoupling mask M_D for every image in a directory')
    parser.add_argument('--snapshot', type=str,default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-gaze360-_1782108357/_epoch_79.pkl',
                        help='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-gaze360-_1782108357/_epoch_79.pkl')
    parser.add_argument('--input_dir', type=str,default='/home/wzw/gaze-dataset/Gaze360/Image/test/Face',
                        help='/home/wzw/gaze-dataset/Gaze360/Image/test/Face')
    parser.add_argument('--output_dir', type=str, default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/vis_results_fused',
                        help='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/vis_results_fused')
    parser.add_argument('--arch', type=str, default='ResNet50',
                        help='Model architecture')
    parser.add_argument('--bins', type=int, default=90,
                        help='Number of bins (90 for Gaze360, 28 for MPIIFaceGaze)')
    parser.add_argument('--gpu', type=str, default='1',
                        help='GPU device id')
    parser.add_argument('--ext', type=str, default='jpg,jpeg,png,bmp',
                        help='Comma-separated list of image extensions to process')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model, pre_url = getArch_weights(args.arch, args.bins)

    print(f"Loading snapshot from {args.snapshot}")
    snapshot = torch.load(args.snapshot, map_location='cpu', weights_only=False)
    if any(k.startswith('module.') for k in snapshot.keys()):
        model = nn.DataParallel(model)
    model.load_state_dict(snapshot)
    model.to(device)
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)

    extensions = [ext.strip().lower() for ext in args.ext.split(',')]
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(args.input_dir, f'*.{ext}')))
        # Also match upper-case extensions
        image_paths.extend(glob.glob(os.path.join(args.input_dir, f'*.{ext.upper()}')))

    # Dedupe: the two globs can overlap
    image_paths = list(set(image_paths))
    if len(image_paths) == 0:
        print(f"No images found for extensions: {args.ext}")
        exit(1)

    print(f"Found {len(image_paths)} images, processing...")

    success_cnt = 0
    for idx, img_path in enumerate(image_paths, 1):
        filename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(filename)[0]
        save_path = os.path.join(args.output_dir, f'{name_without_ext}_vis.png')
        try:
            print(f"[{idx}/{len(image_paths)}] Processing {filename} ...")
            visualize_decoupling_mask(model, img_path, device, save_path)
            mv_save_path = os.path.join(args.output_dir, f'{name_without_ext}_multiview.png')
            visualize_multiview_features(model, img_path, device, mv_save_path)
            success_cnt += 1
        except Exception as e:
            print(f"  Error: failed on {filename} - {e}")

    print(f"Done. {success_cnt}/{len(image_paths)} images succeeded. Results in {args.output_dir}")