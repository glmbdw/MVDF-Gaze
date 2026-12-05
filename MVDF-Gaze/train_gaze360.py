import os
import argparse
import time

import torch.utils.model_zoo as model_zoo
import torch
import torch.nn as nn
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms
import torch.backends.cudnn as cudnn
import torchvision
import torch.nn.functional as F

from l2cs import MVDFGaze, select_device, Gaze360


def parse_args():
    parser = argparse.ArgumentParser(description='Gaze360 with frozen warmup then decoupling/gate regularization (duplicate-safe).')
    parser.add_argument(
        '--gaze360image_dir', dest='gaze360image_dir', help='Directory path for gaze images.',
        default='/home/wzw/gaze-dataset/Gaze360/Image', type=str)
    parser.add_argument(
        '--gaze360label_dir', dest='gaze360label_dir', help='Directory path for gaze labels.',
        default='/home/wzw/gaze-dataset/Gaze360/Label/train.label', type=str)

    parser.add_argument(
        '--output', dest='output', help='Path of output models.',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots',
        type=str)
    parser.add_argument(
        '--snapshot', dest='snapshot', help='Path of model snapshot.',
        default='', type=str)
    parser.add_argument(
        '--gpu', dest='gpu_id', help='GPU device id to use [0].',
        default='1', type=str)
    parser.add_argument(
        '--num_epochs', dest='num_epochs', help='Maximum number of training epochs.',
        default=100, type=int)
    parser.add_argument(
        '--batch_size', dest='batch_size', help='Batch size.',
        default=32, type=int)
    parser.add_argument(
        '--arch', dest='arch', help='Network architecture, default ResNet50.',
        default='ResNet50', type=str)
    parser.add_argument(
        '--alpha', dest='alpha', help='Regression loss coefficient.',
        default=1, type=float)
    parser.add_argument(
        '--lr', dest='lr', help='Base learning rate.',
        default=0.00001, type=float)

    # warmup: epochs to freeze MV-FDA/CFAF
    parser.add_argument(
        '--mvfda_warmup', dest='mvfda_warmup',
        help='Number of epochs to freeze MV-FDA/CFAF before unfreezing.',
        default=20, type=int)
    # decoupling / gate / do-no-harm weights (active after unfreezing)
    parser.add_argument(
        '--beta_dec', dest='beta_dec', help='Decoupling cosine-orthogonality weight.',
        default=10, type=float)
    parser.add_argument(
        '--beta_spa', dest='beta_spa', help='Gate L1 weight (push no-benefit positions to 0).',
        default=1, type=float)
    parser.add_argument(
        '--beta_bin', dest='beta_bin', help='Gate binarization weight (push values to 0/1).',
        default=2, type=float)
    parser.add_argument(
        '--beta_fut', dest='beta_fut',
        help='"Do-no-harm" weight: penalizes only when fusion is worse than the detail-only branch.',
        default=1, type=float)
    args = parser.parse_args()
    return args


def load_filtered_state_dict(model, snapshot):
    model_dict = model.state_dict()
    snapshot = {k: v for k, v in snapshot.items() if k in model_dict}
    model_dict.update(snapshot)
    model.load_state_dict(model_dict)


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
            print('Invalid architecture, using ResNet50.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'
    return model, pre_url


def inter_view_decorrelation_loss(f_detail, f_global):
    """Per-channel cosine orthogonality: keep F_D and F_G as unrelated as possible, Eq. (10)."""
    B, C, H, W = f_detail.shape
    fg = f_detail.view(B, C, -1)
    fn = f_global.view(B, C, -1)
    cos_sim = F.cosine_similarity(fg, fn, dim=2)   # (B, C)
    return cos_sim.abs().mean()


def fusion_gate_loss(gate):
    """
    Returns (sparse, binary):
      sparse = mean(M_F)            biases the gate closed, suppressing useless positions;
      binary = mean(M_F*(1-M_F))    peaks at 0.5 and is 0 at 0/1, pushing the gate to
                                    hard 0/1 values and creating spatial separation.
    """
    sparse = gate.mean()
    binary = (gate * (1.0 - gate)).mean()
    return sparse, binary


def collect_params(modules, bag):
    """Collect module params deduplicated by object id, so each param lands in exactly one group."""
    out = []
    for mod in modules:
        for p in mod.parameters():
            if id(p) not in bag:
                bag.add(id(p))
                out.append(p)
    return out


if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    gpu = select_device(args.gpu_id, batch_size=args.batch_size)
    alpha = args.alpha
    mvfda_warmup = args.mvfda_warmup
    beta_dec = args.beta_dec
    beta_spa = args.beta_spa
    beta_bin = args.beta_bin
    beta_fut = args.beta_fut
    output = args.output

    transformations = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    model, pre_url = getArch_weights(args.arch, 90)
    if args.snapshot == '':
        load_filtered_state_dict(model, model_zoo.load_url(pre_url))
    else:
        saved_state_dict = torch.load(args.snapshot)
        model.load_state_dict(saved_state_dict)

    model.cuda(gpu)
    dataset = Gaze360(args.gaze360label_dir, args.gaze360image_dir, transformations, 180, 4)
    print('Loading data.')
    train_loader = DataLoader(dataset=dataset, batch_size=int(batch_size), shuffle=True,
                              num_workers=4, pin_memory=True)
    torch.backends.cudnn.benchmark = True

    summary_name = '{}_{}'.format('L2CS-gaze360-warmup', int(time.time()))
    output = os.path.join(output, summary_name)
    os.makedirs(output, exist_ok=True)

    criterion = nn.CrossEntropyLoss().cuda(gpu)
    reg_criterion = nn.MSELoss().cuda(gpu)
    softmax = nn.Softmax(dim=1).cuda(gpu)
    idx_tensor = Variable(torch.FloatTensor([idx for idx in range(90)])).cuda(gpu)

    # === mutually exclusive, deduplicated param split ===
    bag = set()
    p_ign = collect_params([model.conv1, model.bn1], bag)
    p_bb  = collect_params([model.layer1, model.layer2, model.layer3, model.layer4], bag)
    p_fc  = collect_params([model.yaw_head, model.pitch_head], bag)
    p_mvfda = collect_params([model.mv_fda, model.cfaf], bag)

    # MV-FDA + CFAF params: lr=0 (frozen) during warmup, unfrozen afterwards
    optimizer = torch.optim.Adam([
        {'params': p_ign, 'lr': 0,        'name': 'ignored'},
        {'params': p_bb,  'lr': args.lr,  'name': 'backbone'},
        {'params': p_fc,  'lr': args.lr,  'name': 'fc'},
        {'params': p_mvfda, 'lr': 0,        'name': 'mvfda'}
    ], args.lr)

    # === post-build self-check: no duplicated params ===
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    occ = {}
    for gi, group in enumerate(optimizer.param_groups):
        for p in group['params']:
            occ.setdefault(id(p), []).append(gi)
    dups = {id_to_name.get(k, '?'): v for k, v in occ.items() if len(v) > 1}
    for group in optimizer.param_groups:
        print(f"  group '{group['name']}': {len(group['params'])} params, lr={group['lr']}")
    print("total unique params:", len(occ), "| duplicates:", dups if dups else "none")

    print(f"\nconfig: gpu={args.gpu_id}, batch={batch_size}, arch={args.arch}, "
          f"mvfda_warmup={mvfda_warmup}, loader={len(train_loader)}\n")

    for epoch in range(num_epochs):
        # warmup over: unfreeze MV-FDA/CFAF
        if epoch == mvfda_warmup:
            for group in optimizer.param_groups:
                if group.get('name') == 'mvfda':
                    group['lr'] = args.lr
            print(f"[epoch {epoch}] MV-FDA/CFAF unfrozen, lr={args.lr}")

        sum_loss_pitch = sum_loss_yaw = it = 0

        for i, (images, labels, cont_labels, name) in enumerate(train_loader):
            images = Variable(images).cuda(gpu)
            label_pitch = Variable(labels[:, 0]).cuda(gpu)
            label_yaw = Variable(labels[:, 1]).cuda(gpu)
            label_pitch_cont = Variable(cont_labels[:, 0]).cuda(gpu)
            label_yaw_cont = Variable(cont_labels[:, 1]).cuda(gpu)

            pitch, yaw, mask_detail, gate, f_detail, f_global, \
                pitch_logits_detail, yaw_logits_detail = model(images)

            # main task: cross-entropy
            loss_pitch = criterion(pitch, label_pitch)
            loss_yaw = criterion(yaw, label_yaw)

            # main task: expected-value regression
            pitch_pred = torch.sum(softmax(pitch) * idx_tensor, 1) * 4 - 180
            yaw_pred = torch.sum(softmax(yaw) * idx_tensor, 1) * 4 - 180
            loss_pitch = loss_pitch + alpha * reg_criterion(pitch_pred, label_pitch_cont)
            loss_yaw = loss_yaw + alpha * reg_criterion(yaw_pred, label_yaw_cont)

            if epoch >= mvfda_warmup:
                # detail-only branch loss (no CFAF), used by the do-no-harm term
                loss_pitch_only = criterion(pitch_logits_detail, label_pitch)
                loss_yaw_only = criterion(yaw_logits_detail, label_yaw)
                pitch_only_pred = torch.sum(softmax(pitch_logits_detail) * idx_tensor, 1) * 4 - 180
                yaw_only_pred = torch.sum(softmax(yaw_logits_detail) * idx_tensor, 1) * 4 - 180
                loss_pitch_only = loss_pitch_only + alpha * reg_criterion(pitch_only_pred, label_pitch_cont)
                loss_yaw_only = loss_yaw_only + alpha * reg_criterion(yaw_only_pred, label_yaw_cont)

                # decoupling orthogonality + gate sparsity/binarization
                loss_dec = inter_view_decorrelation_loss(f_detail, f_global)
                loss_spa, loss_bin = fusion_gate_loss(gate)

                # penalize only when fusion is worse than detail-only
                loss_fut = F.relu(loss_pitch - loss_pitch_only) \
                    + F.relu(loss_yaw - loss_yaw_only)

                loss_aux = beta_dec * loss_dec \
                    + beta_spa * loss_spa \
                    + beta_bin * loss_bin \
                    + beta_fut * loss_fut
                loss_seq = [loss_pitch, loss_yaw, loss_aux]
            else:
                loss_seq = [loss_pitch, loss_yaw]

            sum_loss_pitch += loss_pitch
            sum_loss_yaw += loss_yaw

            grad_seq = [torch.tensor(1.0).cuda(gpu) for _ in range(len(loss_seq))]
            optimizer.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_seq, grad_seq)
            optimizer.step()
            it += 1

            if (i + 1) % 100 == 0:
                if epoch >= mvfda_warmup:
                    print('Epoch [%d/%d] Iter[%d/%d] Yaw %.4f Pitch %.4f Decouple %.4f | '
                          'Gate[min %.3f mean %.3f max %.3f std %.3f]' % (
                              epoch + 1, num_epochs, i + 1, len(dataset) // batch_size,
                              sum_loss_yaw / it, sum_loss_pitch / it, loss_dec.item(),
                              gate.min().item(), gate.mean().item(),
                              gate.max().item(), gate.std().item()))
                else:
                    print('Epoch [%d/%d] Iter[%d/%d] Yaw %.4f Pitch %.4f | '
                          'Gate(frozen)[min %.3f mean %.3f max %.3f]' % (
                              epoch + 1, num_epochs, i + 1, len(dataset) // batch_size,
                              sum_loss_yaw / it, sum_loss_pitch / it,
                              gate.min().item(), gate.mean().item(),
                              gate.max().item()))

        if epoch < num_epochs:
            torch.save(model.state_dict(),
                       os.path.join(output, f'_epoch_{epoch + 1}.pkl'))
            print('Snapshot saved: epoch', epoch + 1)
