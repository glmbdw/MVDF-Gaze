"""
GazeCapture testing.

Evaluate every trained epoch on the official test split, compute the spherical
angular MAE, write a log and plot the MAE-vs-epoch curve.

Protocol (same as the gazecapture branch of train_eth.py):
- GazeCapture labels Xcam,Ycam are in degrees, range +-90 deg, bin width 4 deg, 45 bins
- Prediction: softmax expectation * 4 - 90 (degrees), then radians for the angular error
- Error: angular(gazeto3d(pred), gazeto3d(gt)), same as test.py
- Single-GPU training, so weights carry no DataParallel "module." prefix and load directly
"""

import os
import argparse
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.backends.cudnn as cudnn
import matplotlib
matplotlib.use('Agg')  # headless server: save figures only, never open a window
import matplotlib.pyplot as plt

from l2cs import MVDFGaze, GazeCapture, select_device, natural_keys, gazeto3d, angular

try:
    from tqdm import tqdm
except ImportError:  # fall back to plain iteration when tqdm is not installed
    def tqdm(iterable, **kwargs):
        return iterable


ANGLE = 90
BINWIDTH = 4
NUM_BINS = (2 * ANGLE) // BINWIDTH  # 45


def parse_args():
    parser = argparse.ArgumentParser(description='GazeCapture testing with MVDF-Gaze.')
    parser.add_argument(
        '--gcimage_dir', dest='gcimage_dir',
        default='/home/wzw/gaze-dataset/GazeCapture/Image', type=str)
    parser.add_argument(
        '--gclabel_dir', dest='gclabel_dir',
        default='/home/wzw/gaze-dataset/GazeCapture/Label', type=str)
    parser.add_argument(
        '--split', dest='split', default='test', type=str,
        help='Split to evaluate: test (default) / val / train')
    parser.add_argument(
        '--snapshot', dest='snapshot',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-gazecapture-_1792165506',
        help='Training summary dir (holds _epoch_N.pkl); replace XXXXXXXX with the real timestamp')
    parser.add_argument(
        '--evalpath', dest='evalpath',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/evaluation/L2CS-gazecapture-_1792165506',
        help='Output dir; replace XXXXXXXX with the same timestamp as the snapshot')
    parser.add_argument(
        '--gpu', dest='gpu_id', default='1', type=str)
    parser.add_argument(
        '--batch_size', dest='batch_size', default=100, type=int)
    parser.add_argument(
        '--num_workers', dest='num_workers', default=8, type=int,
        help='Dataloader worker count; raise it when IO-bound (about half the CPU cores)')
    parser.add_argument(
        '--arch', dest='arch', default='ResNet50', type=str)
    parser.add_argument(
        '--epoch', dest='epoch', default='all', type=str,
        help="all (default: every epoch, with a curve) / last / a number, e.g. 60")
    return parser.parse_args()


def getArch(arch, bins):
    if arch == 'ResNet18':
        model = MVDFGaze(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], bins)
    elif arch == 'ResNet34':
        model = MVDFGaze(torchvision.models.resnet.BasicBlock, [3, 4, 6, 3], bins)
    elif arch == 'ResNet101':
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 23, 3], bins)
    elif arch == 'ResNet152':
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 8, 36, 3], bins)
    else:
        if arch != 'ResNet50':
            print('Invalid architecture, ResNet50 used instead.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
    return model


def pick_weights(snapshot_dir, epoch):
    weights = glob(os.path.join(snapshot_dir, '_epoch_*.pkl'))
    weights.sort(key=natural_keys)
    if not weights:
        raise FileNotFoundError('No _epoch_*.pkl under {}'.format(snapshot_dir))
    if epoch.lower() == 'all':
        return weights
    if epoch.lower() == 'last':
        return [weights[-1]]
    target = os.path.join(snapshot_dir, '_epoch_{}.pkl'.format(int(epoch)))
    if not os.path.exists(target):
        raise FileNotFoundError(target)
    return [target]


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    gpu = select_device(args.gpu_id, batch_size=args.batch_size)

    snapshot_dir = os.path.normpath(args.snapshot)
    if args.evalpath:
        evalpath = args.evalpath
    else:
        # The snapshot sits in <root>/.../output/snapshots/<name>; results
        # default to <root>/evaluation/<name>
        project_root = os.path.dirname(
            os.path.dirname(os.path.dirname(snapshot_dir)))  # up three levels: snapshots/output/baseline
        evalpath = os.path.join(os.path.dirname(project_root),
                                'evaluation', os.path.basename(snapshot_dir))
    os.makedirs(evalpath, exist_ok=True)

    # Fixed 448x448: GazeCapture face crops have mixed aspect ratios, so force a
    # square to allow batching
    transformations = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    gaze_dataset = GazeCapture(args.gclabel_dir, args.gcimage_dir,
                               transformations, ANGLE, BINWIDTH, split=args.split)
    test_loader = DataLoader(
        dataset=gaze_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=(4 if args.num_workers > 0 else None))
    print('Test split "{}": {} samples'.format(args.split, len(gaze_dataset)))

    weights = pick_weights(snapshot_dir, args.epoch)
    softmax = nn.Softmax(dim=1)

    log_path = os.path.join(evalpath, 'gazecapture_{}.log'.format(args.split))
    epoch_list, avg_MAE = [], []

    with open(log_path, 'w') as outfile:
        configuration = (
            "\ntest configuration: gpu_id={}, batch_size={}, arch={}, "
            "bins={}, angle={}, bin_width={}, split={}\n"
            "Start testing dataset=gazecapture, snapshot={}\n".format(
                args.gpu_id, args.batch_size, args.arch,
                NUM_BINS, ANGLE, BINWIDTH, args.split, snapshot_dir))
        print(configuration)
        outfile.write(configuration)

        for weight_path in weights:
            epochs = os.path.basename(weight_path)
            model = getArch(args.arch, NUM_BINS)
            saved_state_dict = torch.load(
                weight_path, map_location=gpu, weights_only=True)
            model.load_state_dict(saved_state_dict)
            model.cuda(gpu)
            model.eval()

            total = 0
            avg_error = 0.0
            sum_pitch = 0.0
            sum_yaw = 0.0
            idx_tensor = torch.arange(NUM_BINS, dtype=torch.float32).cuda(gpu)

            with torch.no_grad():
                bar = tqdm(test_loader, desc=epochs, leave=False, ncols=100)
                for images, labels, cont_labels, name in bar:
                    images = Variable(images).cuda(gpu)
                    total += cont_labels.size(0)

                    # labels are in degrees, convert to radians
                    label_pitch = cont_labels[:, 0].float() * np.pi / 180
                    label_yaw = cont_labels[:, 1].float() * np.pi / 180

                    gaze_pitch, gaze_yaw, *_ = model(images)

                    # continuous prediction: softmax expectation * bin_width - angle (deg), then radians
                    pitch_pred = torch.sum(
                        softmax(gaze_pitch) * idx_tensor, 1).cpu() * BINWIDTH - ANGLE
                    yaw_pred = torch.sum(
                        softmax(gaze_yaw) * idx_tensor, 1).cpu() * BINWIDTH - ANGLE
                    pitch_pred = pitch_pred * np.pi / 180
                    yaw_pred = yaw_pred * np.pi / 180

                    for p, y, pl, yl in zip(pitch_pred, yaw_pred,
                                            label_pitch, label_yaw):
                        avg_error += angular(gazeto3d([p, y]), gazeto3d([pl, yl]))
                        sum_pitch += abs(float(p) - float(pl)) * 180 / np.pi
                        sum_yaw += abs(float(y) - float(yl)) * 180 / np.pi

            mae = avg_error / total
            mae_pitch = sum_pitch / total
            mae_yaw = sum_yaw / total
            epoch_num = ''.join(filter(str.isdigit, epochs))
            epoch_list.append(epoch_num)
            avg_MAE.append(mae)

            loger = ('[{}---gazecapture] Total:{}  MAE:{:.4f}  '
                     'Pitch:{:.4f}  Yaw:{:.4f}\n').format(
                         epochs, total, mae, mae_pitch, mae_yaw)
            outfile.write(loger)
            print(loger.strip())

    # summary + curve
    best_idx = int(np.argmin(avg_MAE))
    summary = ('\nBest epoch: {}  MAE: {:.4f}\n'
               'Last epoch: {}  MAE: {:.4f}\n').format(
                   epoch_list[best_idx], avg_MAE[best_idx],
                   epoch_list[-1], avg_MAE[-1])
    print(summary)
    with open(log_path, 'a') as outfile:
        outfile.write(summary)

    fig = plt.figure(figsize=(14, 8))
    plt.xlabel('epoch')
    plt.ylabel('MAE (degree)')
    plt.title('GazeCapture gaze angular error')
    plt.plot(epoch_list, avg_MAE, color='k', label='mae')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.4)
    png_path = os.path.join(evalpath, 'gazecapture_{}.png'.format(args.split))
    fig.savefig(png_path, format='png')
    plt.close(fig)
    print('log: {}\ncurve: {}'.format(log_path, png_path))
