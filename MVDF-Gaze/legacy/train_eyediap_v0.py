"""
EYEDIAP four-fold cross-validation training script (MVDFGaze + MVFDA / CFAF).

Split: auto-discover p*.label under the Label directory, sort by participant
id, then split evenly into 4 folds with np.array_split; each fold is tested
while the other 3 train (for testing run test_eyediap.py, same split logic).
"""

import os
import re
import argparse
import time
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
import torch.backends.cudnn as cudnn
import torchvision
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms

from l2cs import MVDFGaze, select_device, EyeDiap


def parse_args():
    parser = argparse.ArgumentParser(description='EYEDIAP 4-fold training with L2CSNet.')
    parser.add_argument(
        '--ediimage_dir', dest='ediimage_dir',
        help='EYEDIAP Image directory (contains p1/face etc.)',
        default='/home/wzw/gaze-dataset/EyeDiap/Image', type=str)
    parser.add_argument(
        '--edilabel_dir', dest='edilabel_dir',
        help='EYEDIAP Label directory (contains p1.label ...)',
        default='/home/wzw/gaze-dataset/EyeDiap/Label', type=str)
    parser.add_argument(
        '--output', dest='output', help='Root directory for model outputs',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/'
                'L2CS-Net-main-baseline/output/snapshots', type=str)
    parser.add_argument(
        '--snapshot', dest='snapshot', help='Optional weights path for init/resume',
        default='', type=str)
    parser.add_argument(
        '--gpu', dest='gpu_id', help='GPU id, e.g. 0',
        default='0', type=str)
    parser.add_argument(
        '--num_epochs', dest='num_epochs', default=100, type=int)
    parser.add_argument(
        '--batch_size', dest='batch_size', default=16, type=int)
    parser.add_argument(
        '--arch', dest='arch', default='ResNet50', type=str)
    parser.add_argument(
        '--alpha', dest='alpha', default=1, type=float,
        help='Regression loss coefficient')
    parser.add_argument(
        '--lr', dest='lr', default=1e-5, type=float)
    parser.add_argument(
        '--num_folds', dest='num_folds', default=4, type=int)
    parser.add_argument(
        '--fold_seed', dest='fold_seed', default=0, type=int,
        help='Random seed for the participant split (default 0); must match train and test')
    parser.add_argument(
        '--angle', dest='angle', default=42, type=int,
        help='Angle range in degrees, default 42')
    parser.add_argument(
        '--bin_width', dest='bin_width', default=3, type=int,
        help='Bin width in degrees, default 3 (28 bins in total)')
    parser.add_argument(
        '--sessions', dest='sessions', default='all', type=str,
        help="all / cs / ft (CS=screen target, FT=floating target), default all")
    parser.add_argument(
        '--fda_warmup', dest='fda_warmup', default=20, type=int,
        help='Epochs before MVFDA/CFAF are unfrozen')
    return parser.parse_args()


# ---- Parameter groups (recurse=False to avoid collecting a param twice) ----
def get_ignored_params(model):
    for module in [model.conv1, model.bn1, model.fc_finetune]:
        for module_name, child in module.named_modules():
            if 'bn' in module_name:
                child.eval()
            for _, param in child.named_parameters(recurse=False):
                yield param


def get_non_ignored_params(model):
    for module in [model.layer1, model.layer2, model.layer3, model.layer4]:
        for module_name, child in module.named_modules():
            if 'bn' in module_name:
                child.eval()
            for _, param in child.named_parameters(recurse=False):
                yield param


def get_fc_params(model):
    for module in [model.yaw_head, model.pitch_head]:
        for _, child in module.named_modules():
            for _, param in child.named_parameters(recurse=False):
                yield param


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
            print('Invalid architecture, ResNet50 used instead.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'
    return model, pre_url


def load_filtered_state_dict(model, snapshot):
    model_dict = model.state_dict()
    snapshot = {k: v for k, v in snapshot.items() if k in model_dict}
    model_dict.update(snapshot)
    model.load_state_dict(model_dict)


def inter_view_decorrelation_loss(f_detail, f_global):
    b, c, _, _ = f_detail.shape
    fg = f_detail.view(b, c, -1)
    fn = f_global.view(b, c, -1)

    loss_ortho = F.cosine_similarity(fg, fn, dim=2).abs().mean()

    energy_gaze = fg.norm(dim=2).mean()
    energy_nongaze = fn.norm(dim=2).mean()
    loss_balance = (energy_gaze - energy_nongaze).abs() / (
        energy_gaze + energy_nongaze + 1e-8)

    return loss_ortho + loss_balance


def build_transform():
    # Fixed 448x448: EYEDIAP face crops have mixed aspect ratios, so force square to batch
    return transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


# ---- Fold split (test_eyediap.py uses the same implementation) ----
def discover_subjects(label_dir):
    subjects = sorted({
        int(re.search(r'p(\d+)\.label', os.path.basename(f)).group(1))
        for f in glob(os.path.join(label_dir, '*.label'))
    })
    if not subjects:
        raise FileNotFoundError('No p*.label under {}'.format(label_dir))
    return subjects


def split_folds(subjects, num_folds, seed=0):
    # Common practice: shuffle participants into num_folds groups (fixed seed
    # for reproducibility; the test script uses the same function and seed)
    order = np.array(subjects).copy()
    np.random.RandomState(seed).shuffle(order)
    return [list(a) for a in np.array_split(order, num_folds)]


def train_fold(args, train_subjects, num_bins, output_dir, device):
    model, pre_url = getArch_weights(args.arch, num_bins)
    if args.snapshot:
        saved_state_dict = torch.load(args.snapshot, map_location=device)
        model.load_state_dict(saved_state_dict)
    else:
        load_filtered_state_dict(model, model_zoo.load_url(pre_url))
    model.to(device)

    dataset = EyeDiap(args.edilabel_dir, args.ediimage_dir, build_transform(),
                      args.angle, args.bin_width,
                      subjects=train_subjects, sessions=args.sessions)
    if len(dataset) == 0:
        raise RuntimeError('Train fold is empty, check paths / sessions / angle.')

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True)
    cudnn.benchmark = True
    os.makedirs(output_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss().to(device)
    reg_criterion = nn.MSELoss().to(device)
    softmax = nn.Softmax(dim=1).to(device)
    idx_tensor = torch.arange(num_bins, dtype=torch.float32).to(device)

    fda_future_params = list(model.mv_fda.parameters()) + \
        list(model.cfaf.parameters())
    optimizer = torch.optim.Adam([
        {'params': get_ignored_params(model), 'lr': 0, 'name': 'ignored'},
        {'params': get_non_ignored_params(model), 'lr': args.lr, 'name': 'backbone'},
        {'params': get_fc_params(model), 'lr': args.lr, 'name': 'fc'},
        {'params': fda_future_params, 'lr': 0, 'name': 'fda'},
    ], args.lr)

    print('train subjects={}, {} samples ({} iters/epoch), output={}'.format(
        train_subjects, len(dataset), len(loader), output_dir))

    for epoch in range(args.num_epochs):
        if epoch == args.fda_warmup:
            for group in optimizer.param_groups:
                if group.get('name') == 'fda':
                    group['lr'] = args.lr
                    print('MVFDA/CFAF unfrozen, lr={}'.format(args.lr))

        sum_pitch = sum_yaw = 0.0
        it = 0

        for i, (images, labels, cont_labels, names) in enumerate(loader):
            images = Variable(images).to(device)
            label_pitch = labels[:, 0].to(device).long()
            label_yaw = labels[:, 1].to(device).long()
            cont_pitch = cont_labels[:, 0].to(device).float()
            cont_yaw = cont_labels[:, 1].to(device).float()

            pitch, yaw, mask_detail, gate, f_detail, f_global, pitch_logits_detail, yaw_logits_detail = \
                model(images)

            loss_pitch = criterion(pitch, label_pitch)
            loss_yaw = criterion(yaw, label_yaw)

            pitch_pred = torch.sum(softmax(pitch) * idx_tensor, 1) * \
                args.bin_width - args.angle
            yaw_pred = torch.sum(softmax(yaw) * idx_tensor, 1) * \
                args.bin_width - args.angle
            loss_pitch = loss_pitch + args.alpha * \
                reg_criterion(pitch_pred, cont_pitch)
            loss_yaw = loss_yaw + args.alpha * \
                reg_criterion(yaw_pred, cont_yaw)

            sum_pitch += loss_pitch.item()
            sum_yaw += loss_yaw.item()

            if epoch >= args.fda_warmup:
                loss_decouple = inter_view_decorrelation_loss(f_detail, f_global)

                loss_po = criterion(pitch_logits_detail, label_pitch)
                loss_yo = criterion(yaw_logits_detail, label_yaw)
                po_pred = torch.sum(softmax(pitch_logits_detail) * idx_tensor, 1) * \
                    args.bin_width - args.angle
                yo_pred = torch.sum(softmax(yaw_logits_detail) * idx_tensor, 1) * \
                    args.bin_width - args.angle
                loss_po = loss_po + args.alpha * reg_criterion(po_pred, cont_pitch)
                loss_yo = loss_yo + args.alpha * reg_criterion(yo_pred, cont_yaw)

                loss_future = F.relu(loss_pitch - loss_po) + \
                    F.relu(loss_yaw - loss_yo)

                loss_main = (loss_pitch + loss_yaw).detach()
                aux_raw = loss_decouple + loss_future
                scale = (loss_main * 0.05) / (aux_raw.detach() + 1e-8)
                loss_aux = scale * aux_raw

                loss_seq = [loss_pitch, loss_yaw, loss_aux]
            else:
                loss_decouple = loss_future = None
                loss_seq = [loss_pitch, loss_yaw]

            grad_seq = [torch.tensor(1.0, device=device) for _ in loss_seq]
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_seq, grad_seq)
            optimizer.step()
            it += 1

            if (i + 1) % 100 == 0:
                msg = 'Epoch [{}/{}], Iter [{}/{}] Yaw {:.4f} Pitch {:.4f}'.format(
                    epoch + 1, args.num_epochs, i + 1,
                    len(dataset) // args.batch_size,
                    sum_yaw / it, sum_pitch / it)
                if loss_future is not None:
                    msg += ' Decouple {:.4f} Future {:.4f}'.format(
                        loss_decouple.item(), loss_future.item())
                print(msg)

        if epoch < args.num_epochs:
            torch.save(model.state_dict(),
                       os.path.join(output_dir, '_epoch_{}.pkl'.format(epoch + 1)))
            print('snapshot _epoch_{}.pkl'.format(epoch + 1))


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    device = select_device(args.gpu_id, batch_size=args.batch_size)

    num_bins = (2 * args.angle) // args.bin_width
    subjects = discover_subjects(args.edilabel_dir)
    folds = split_folds(subjects, args.num_folds, args.fold_seed)

    print('subjects ({}): {}'.format(len(subjects), subjects))
    print('fold assignment:')
    for k in range(args.num_folds):
        print('   fold{} -> test {}'.format(k, folds[k]))

    summary_name = 'L2CS-eyediap-{}'.format(int(time.time()))
    summary_dir = os.path.join(args.output, summary_name)

    for fold in range(args.num_folds):
        test_subjects = folds[fold]
        train_subjects = [s for k in range(args.num_folds)
                          if k != fold for s in folds[k]]
        print('\n========== Fold {}/{}: test={} train={} subjects =========='.format(
            fold, args.num_folds - 1, test_subjects, len(train_subjects)))
        fold_dir = os.path.join(summary_dir, 'fold{}'.format(fold))
        train_fold(args, train_subjects, num_bins, fold_dir, device)
