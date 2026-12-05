"""
EYEDIAP four-fold cross-validation testing.

For each fold: load that fold's trained model, run inference on the held-out
participants and compute the spherical angular error (same protocol as test.py:
angular(gazeto3d(pred), gazeto3d(gt))), grouped by session type
(CS = screen target / FT = floating target). Reports the pooled MAE over all
folds and the mean of the four fold MAEs.

Note: this script reuses train_eyediap's participant discovery, fold split and
model construction so that the train/test split is identical.
"""

import os
import argparse
from glob import glob

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from l2cs import select_device, EyeDiap, gazeto3d, angular, natural_keys
from train_eyediap import (
    discover_subjects, split_folds, getArch_weights, build_transform
)


def parse_args():
    parser = argparse.ArgumentParser(description='EYEDIAP 4-fold testing.')
    parser.add_argument(
        '--snapshot', dest='snapshot',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-eyediap-ablation-gate_fut',
        help='Training summary dir (holds fold0..3, each with _epoch_N.pkl)')
    parser.add_argument(
        '--evalpath', dest='evalpath',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/evaluation/L2CS-eyediap-ablation-gate_fut',
        help='Output dir for the evaluation results')
    parser.add_argument(
        '--ediimage_dir', dest='ediimage_dir',
        default='/home/wzw/gaze-dataset/EyeDiap/Image', type=str)
    parser.add_argument(
        '--edilabel_dir', dest='edilabel_dir',
        default='/home/wzw/gaze-dataset/EyeDiap/Label', type=str)
    parser.add_argument(
        '--gpu', dest='gpu_id', default='0', type=str)
    parser.add_argument(
        '--batch_size', dest='batch_size', default=100, type=int)
    parser.add_argument(
        '--arch', dest='arch', default='ResNet50', type=str)
    parser.add_argument(
        '--num_folds', dest='num_folds', default=4, type=int)
    parser.add_argument(
        '--fold_seed', dest='fold_seed', default=0, type=int,
        help='Random split seed; must match training (default 0)')
    parser.add_argument(
        '--angle', dest='angle', default=42, type=int)
    parser.add_argument(
        '--bin_width', dest='bin_width', default=3, type=int)
    parser.add_argument(
        '--sessions', dest='sessions', default='all', type=str,
        help="all / cs / ft; must match training (default all)")
    parser.add_argument(
        '--epoch', dest='epoch', default='last', type=str,
        help="Epoch to evaluate: last (default, highest index) or a number, e.g. 60")
    return parser.parse_args()


def pick_weight(fold_dir, epoch):
    weights = glob(os.path.join(fold_dir, '_epoch_*.pkl'))
    weights.sort(key=natural_keys)
    if not weights:
        raise FileNotFoundError('No _epoch_*.pkl under {}'.format(fold_dir))
    if epoch.lower() == 'last':
        return weights[-1]
    target = os.path.join(fold_dir, '_epoch_{}.pkl'.format(int(epoch)))
    if not os.path.exists(target):
        raise FileNotFoundError(target)
    return target


def evaluate_fold(args, test_subjects, num_bins, weight_path, device):
    model, _ = getArch_weights(args.arch, num_bins)
    state_dict = torch.load(weight_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    dataset = EyeDiap(args.edilabel_dir, args.ediimage_dir, build_transform(),
                      args.angle, args.bin_width,
                      subjects=test_subjects, sessions=args.sessions)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)

    softmax = nn.Softmax(dim=1).to(device)
    idx_tensor = torch.arange(num_bins, dtype=torch.float32).to(device)

    records = []  # (error_deg, session_tag)
    with torch.no_grad():
        for images, labels, cont_labels, names in loader:
            images = images.to(device)

            pitch_g, yaw_g, *_ = model(images)
            pitch_p = torch.sum(softmax(pitch_g) * idx_tensor, 1) * \
                args.bin_width - args.angle
            yaw_p = torch.sum(softmax(yaw_g) * idx_tensor, 1) * \
                args.bin_width - args.angle

            pitch_p = pitch_p.cpu() * np.pi / 180
            yaw_p = yaw_p.cpu() * np.pi / 180
            gt_pitch = cont_labels[:, 0].float().cpu() * np.pi / 180
            gt_yaw = cont_labels[:, 1].float().cpu() * np.pi / 180

            for p, y, gp, gy, nm in zip(pitch_p, yaw_p, gt_pitch, gt_yaw, names):
                err = angular(gazeto3d([p, y]), gazeto3d([gp, gy]))
                tag = nm.split('_')[2]
                records.append((err, tag))

    return records


def mean_or_nan(arr):
    return float(np.mean(arr)) if len(arr) else float('nan')


if __name__ == '__main__':
    args = parse_args()
    device = select_device(args.gpu_id, batch_size=args.batch_size)
    num_bins = (2 * args.angle) // args.bin_width

    subjects = discover_subjects(args.edilabel_dir)
    folds = split_folds(subjects, args.num_folds, args.fold_seed)

    os.makedirs(args.evalpath, exist_ok=True)
    log_path = os.path.join(args.evalpath, 'eyediap.log')
    log = open(log_path, 'w')

    def emit(line=''):
        print(line)
        log.write(line + '\n')

    emit('test configuration: snapshot={}, epoch={}, sessions={}, '
         'arch={}, angle={}, bins={}'.format(
             args.snapshot, args.epoch, args.sessions, args.arch,
             args.angle, num_bins))

    fold_maes = []
    pooled = []

    for fold in range(args.num_folds):
        test_subjects = folds[fold]
        fold_dir = os.path.join(args.snapshot, 'fold{}'.format(fold))
        weight_path = pick_weight(fold_dir, args.epoch)

        emit('\n----- Fold {}/{}: test subjects={} -----'.format(
            fold, args.num_folds - 1, test_subjects))
        emit('weight: {}'.format(weight_path))

        records = evaluate_fold(args, test_subjects, num_bins,
                                weight_path, device)
        errors = np.array([r[0] for r in records])
        cs = np.array([r[0] for r in records if r[1].lower() == 'cs'])
        ft = np.array([r[0] for r in records if r[1].lower() == 'ft'])

        emit('n={}  MAE={:.3f} (std {:.3f})  CS n={} MAE={:.3f}  '
             'FT n={} MAE={:.3f}'.format(
                 len(errors), errors.mean(), errors.std(),
                 len(cs), mean_or_nan(cs),
                 len(ft), mean_or_nan(ft)))

        fold_maes.append(errors.mean())
        pooled.append(errors)

    pooled = np.concatenate(pooled)
    emit('\n================ SUMMARY ================')
    emit('Pooled MAE over all folds : {:.3f} (n={})'.format(
        pooled.mean(), len(pooled)))
    emit('Mean of 4 fold MAEs       : {:.3f}'.format(np.mean(fold_maes)))
    emit('Per-fold MAEs             : {}'.format(
        ['{:.3f}'.format(v) for v in fold_maes]))

    log.close()
    print('\nlog written to {}'.format(log_path))
