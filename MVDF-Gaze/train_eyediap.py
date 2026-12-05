"""
EYEDIAP four-fold cross-validation training (MVDF-Gaze with MV-FDA / CFAF).

Losses follow the paper (three structure regularizers; gate sparsity and
binarization are merged into one L_gate):
    L = L_gaze + beta_dec*L_dec + L_gate + beta_fut*L_fut
        L_gaze = L_cls + alpha*L_reg                      (alpha=1)
        L_dec  = mean |cos(F_D, F_G)|                     (beta_dec=10, Eq. 10)
        L_gate = beta_spa*E[M_F] + beta_bin*E[M_F(1-M_F)]  (beta_spa=1, beta_bin=2, Eq. 11+12)
        L_fut  = [lp-lp0]+ + [ly-ly0]+                    (beta_fut=1, Eq. 13)
    The first mvfda_warmup epochs freeze MV-FDA/CFAF and disable all structure
    regularizers.

Ablation switches (module structure is never removed, only the regularizer):
    --no_dec / --no_gate / --no_fut
    full      : all three (default)
    dec       : only L_dec
    gate      : only L_gate
    fut       : only L_fut
    dec_gate  : L_dec + L_gate
    dec_fut   : L_dec + L_fut
    gate_fut  : L_gate + L_fut
    none      : no regularizer (pure L_gaze)

Split: p*.label files are discovered automatically and shuffled into 4 folds with
a fixed seed; training and testing share that seed (see test_eyediap.py).
"""

import os
import re
import argparse
import shutil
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
    parser = argparse.ArgumentParser(description='EYEDIAP 4-fold training with MVDF-Gaze.')
    parser.add_argument(
        '--ediimage_dir', dest='ediimage_dir',
        default='/home/wzw/gaze-dataset/EyeDiap/Image', type=str)
    parser.add_argument(
        '--edilabel_dir', dest='edilabel_dir',
        default='/home/wzw/gaze-dataset/EyeDiap/Label', type=str)
    parser.add_argument(
        '--output', dest='output',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/'
                'L2CS-Net-main-baseline/output/snapshots', type=str)
    parser.add_argument(
        '--snapshot', dest='snapshot', default='', type=str)
    parser.add_argument(
        '--gpu', dest='gpu_id', default='0', type=str)
    parser.add_argument(
        '--num_epochs', dest='num_epochs', default=80, type=int)
    parser.add_argument(
        '--save_interval', dest='save_interval', default=20, type=int,
        help='Save a checkpoint every N epochs (default 20); the last epoch is always saved')
    parser.add_argument(
        '--batch_size', dest='batch_size', default=16, type=int)
    parser.add_argument(
        '--arch', dest='arch', default='ResNet50', type=str)
    parser.add_argument(
        '--alpha', dest='alpha', default=1, type=float)
    parser.add_argument(
        '--lr', dest='lr', default=1e-5, type=float)
    parser.add_argument(
        '--num_folds', dest='num_folds', default=4, type=int)
    parser.add_argument(
        '--fold_seed', dest='fold_seed', default=0, type=int)
    parser.add_argument(
        '--angle', dest='angle', default=42, type=int)
    parser.add_argument(
        '--bin_width', dest='bin_width', default=3, type=int)
    parser.add_argument(
        '--sessions', dest='sessions', default='all', type=str,
        help='all / cs / ds')
    parser.add_argument(
        '--mvfda_warmup', '--fda_warmup', dest='mvfda_warmup', default=20, type=int)

    # ---- fixed weights of the structure regularizers (Eq. 14) ----
    parser.add_argument(
        '--beta_dec', dest='beta_dec', default=10, type=float)
    parser.add_argument(
        '--beta_spa', dest='beta_spa', default=1, type=float)
    parser.add_argument(
        '--beta_bin', dest='beta_bin', default=2, type=float)
    parser.add_argument(
        '--beta_fut', dest='beta_fut', default=1, type=float)

    # ---- ablation switches (all three on by default; modules stay intact) ----
    parser.add_argument(
        '--no_dec', dest='use_dec', action='store_false',
        help='Disable L_dec (decorrelation orthogonality)')
    parser.add_argument(
        '--no_gate', dest='use_gate', action='store_false',
        help='Disable L_gate (gate sparsity + binarization)')
    parser.add_argument(
        '--no_fut', dest='use_fut', action='store_false',
        help='Disable L_fut (non-degenerate fusion)')
    parser.set_defaults(use_dec=True, use_gate=True, use_fut=True)

    parser.add_argument(
        '--tag', dest='tag', default='', type=str,
        help='Output-dir config tag; derived from the switches when empty')
    parser.add_argument(
        '--no_augment', dest='augment', action='store_false',
        help='Disable data augmentation')
    parser.set_defaults(augment=True)
    return parser.parse_args()


def config_tag(args):
    if args.tag:
        return args.tag
    on = []
    if args.use_dec:
        on.append('dec')
    if args.use_gate:
        on.append('gate')
    if args.use_fut:
        on.append('fut')
    return '_'.join(on) if on else 'none'


# ---- param groups: recurse=False so no parameter is collected twice ----
def get_ignored_params(model):
    for module in [model.conv1, model.bn1]:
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
    """Eq. (10) L_dec: mean absolute per-channel cosine between F_D and F_G."""
    b, c, _, _ = f_detail.shape
    fg = f_detail.view(b, c, -1)
    fn = f_global.view(b, c, -1)
    return F.cosine_similarity(fg, fn, dim=2).abs().mean()


def fusion_gate_loss(gate, beta_spa=1.0, beta_bin=2.0):
    """
    Gate regularizer (the paper's L_spa + L_bin, merged into L_gate):
      L_spa = mean(M_F)                    sparsity, keeps the gate mostly closed
      L_bin = mean(M_F * (1 - M_F))        binarization, pushes values to 0/1
    Returns (merged L_gate, L_spa, L_bin).
    """
    spa = gate.mean()
    bina = (gate * (1.0 - gate)).mean()
    return beta_spa * spa + beta_bin * bina, spa, bina


def build_transform(train=False):
    # Fixed 448x448: EYEDIAP face crops have mixed aspect ratios, so force a
    # square to allow batching
    t = [transforms.Resize((448, 448))]
    if train:
        t += [
            transforms.RandomApply(
                [transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                        saturation=0.3, hue=0.05)], p=0.5),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)], p=0.2),
        ]
    t += [
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ]
    if train:
        t += [transforms.RandomErasing(p=0.25, scale=(0.02, 0.1))]
    return transforms.Compose(t)


def discover_subjects(label_dir):
    subjects = sorted({
        int(re.search(r'p(\d+)\.label', os.path.basename(f)).group(1))
        for f in glob(os.path.join(label_dir, '*.label'))
    })
    if not subjects:
        raise FileNotFoundError('No p*.label under {}'.format(label_dir))
    return subjects


def split_folds(subjects, num_folds, seed=0):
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

    dataset = EyeDiap(args.edilabel_dir, args.ediimage_dir,
                      build_transform(train=args.augment),
                      args.angle, args.bin_width,
                      subjects=train_subjects, sessions=args.sessions,
                      augment=args.augment)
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

    mvfda_cfaf_params = list(model.mv_fda.parameters()) + \
        list(model.cfaf.parameters())
    optimizer = torch.optim.Adam([
        {'params': get_ignored_params(model), 'lr': 0, 'name': 'ignored'},
        {'params': get_non_ignored_params(model), 'lr': args.lr, 'name': 'backbone'},
        {'params': get_fc_params(model), 'lr': args.lr, 'name': 'fc'},
        {'params': mvfda_cfaf_params, 'lr': 0, 'name': 'mvfda'},
    ], args.lr)

    print('train subjects={}, {} samples ({} iters/epoch), output={}'.format(
        train_subjects, len(dataset), len(loader), output_dir))

    for epoch in range(args.num_epochs):
        if epoch == args.mvfda_warmup:
            for group in optimizer.param_groups:
                if group.get('name') == 'mvfda':
                    group['lr'] = args.lr
            print('MVFDA/CFAF unfrozen, regularizers enabled '
                  '(dec={}, gate={}, fut={})'.format(
                      args.use_dec, args.use_gate, args.use_fut))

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

            # ---- task loss L_gaze = L_cls + alpha*L_reg ----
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

            logs = {}
            loss_seq = [loss_pitch, loss_yaw]

            # ---- structure regularizers (after warmup, per switch) ----
            if epoch >= args.mvfda_warmup:
                loss_aux = torch.zeros((), device=device)

                if args.use_dec:
                    loss_dec = inter_view_decorrelation_loss(f_detail, f_global)
                    loss_aux = loss_aux + args.beta_dec * loss_dec
                    logs['dec'] = float(loss_dec.item())

                if args.use_gate:
                    loss_gate, l_spa, l_bin = fusion_gate_loss(
                        gate, args.beta_spa, args.beta_bin)
                    loss_aux = loss_aux + loss_gate
                    logs['spa'] = float(l_spa.item())
                    logs['bin'] = float(l_bin.item())

                if args.use_fut:
                    loss_po = criterion(pitch_logits_detail, label_pitch)
                    loss_yo = criterion(yaw_logits_detail, label_yaw)
                    po_pred = torch.sum(softmax(pitch_logits_detail) * idx_tensor, 1) * \
                        args.bin_width - args.angle
                    yo_pred = torch.sum(softmax(yaw_logits_detail) * idx_tensor, 1) * \
                        args.bin_width - args.angle
                    loss_po = loss_po + args.alpha * reg_criterion(po_pred, cont_pitch)
                    loss_yo = loss_yo + args.alpha * reg_criterion(yo_pred, cont_yaw)
                    loss_fut = F.relu(loss_pitch - loss_po) + \
                        F.relu(loss_yaw - loss_yo)
                    loss_aux = loss_aux + args.beta_fut * loss_fut
                    logs['fut'] = float(loss_fut.item())

                if logs:
                    loss_seq.append(loss_aux)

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
                if 'dec' in logs:
                    msg += ' Dec {:.4f}'.format(logs['dec'])
                if 'spa' in logs:
                    msg += ' Spa {:.4f} Bin {:.4f}'.format(logs['spa'], logs['bin'])
                if 'fut' in logs:
                    msg += ' Fut {:.4f}'.format(logs['fut'])
                print(msg)

        # _latest.pkl is overwritten every epoch (crash recovery, no weight
        # pile-up); a checkpoint is kept every save_interval epochs and on the last.
        latest_path = os.path.join(output_dir, '_latest.pkl')
        torch.save(model.state_dict(), latest_path)
        if (epoch + 1) % args.save_interval == 0 or epoch == args.num_epochs - 1:
            cp_path = os.path.join(
                output_dir, '_epoch_{}.pkl'.format(epoch + 1))
            shutil.copyfile(latest_path, cp_path)
            print('snapshot _epoch_{}.pkl'.format(epoch + 1))


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    device = select_device(args.gpu_id, batch_size=args.batch_size)

    num_bins = (2 * args.angle) // args.bin_width
    subjects = discover_subjects(args.edilabel_dir)
    folds = split_folds(subjects, args.num_folds, args.fold_seed)
    tag = config_tag(args)

    print('subjects ({}): {}'.format(len(subjects), subjects))
    print('ablation tag = {} (dec={}, gate={}, fut={})'.format(
        tag, args.use_dec, args.use_gate, args.use_fut))
    print('fold assignment:')
    for k in range(args.num_folds):
        print('   fold{} -> test {}'.format(k, folds[k]))

    # Deterministic dir name from the tag so ablation scripts can locate
    # the train/test results
    summary_dir = os.path.join(args.output, 'L2CS-eyediap-ablation-{}'.format(tag))

    for fold in range(args.num_folds):
        test_subjects = folds[fold]
        train_subjects = [s for k in range(args.num_folds)
                          if k != fold for s in folds[k]]
        print('\n========== Fold {}/{}: tag={} test={} train={} subjects =========='.format(
            fold, args.num_folds - 1, tag, test_subjects, len(train_subjects)))
        fold_dir = os.path.join(summary_dir, 'fold{}'.format(fold))
        train_fold(args, train_subjects, num_bins, fold_dir, device)
