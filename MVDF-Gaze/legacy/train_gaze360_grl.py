"""
L2CS-Net (MVFDA + CFAF) Gaze360 training -- with a GRL adversarial constraint
================================================================
Adds to the gaze360 branch of the original train.py:
  1. Gradient Reversal Layer (GRL)
  2. A gaze adversary head on top of f_global (same shape as the main heads)
  3. Adversarial loss (CE + MSE) through the GRL, so f_global holds no gaze cue

All original losses are kept:
  - Main loss: CE + alpha*MSE (pitch / yaw)
  - Orthogonal decoupling: 10 * inter_view_decorrelation_loss
  - Sparsity: 5 * gate_sparsity_loss(gate)

Usage:
  python train_gaze360_grl.py \
      --gaze360image_dir /path/to/Gaze360/Image \
      --gaze360label_dir /path/to/Gaze360/Label/train.label \
      --gpu 0 --num_epochs 100 --batch_size 32 \
      --grl_lambda 0.1
"""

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


# ============================================================================
# Added 1: GRL (gradient reversal layer)
# ============================================================================
class GradientReversalFunction(torch.autograd.Function):
    """Identity forward; multiply the gradient by -lambda_ on the backward pass."""
    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambda_ * grad_output, None


def grad_reverse(x, lambda_=1.0):
    return GradientReversalFunction.apply(x, lambda_)


# ============================================================================
# Added 2: gaze adversary head (same shape as yaw_head / pitch_head, own params)
# ============================================================================
class GazeAdversaryHead(nn.Module):
    def __init__(self, in_features, bins):
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc_yaw = nn.Linear(in_features, bins)
        self.fc_pitch = nn.Linear(in_features, bins)

    def forward(self, x):
        v = self.avgpool(x).view(x.size(0), -1)
        return self.fc_pitch(v), self.fc_yaw(v)


# ============================================================================
# The functions below match the original train.py
# ============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='Gaze360 training with GRL')
    parser.add_argument('--gaze360image_dir', default='/home/wzw/gaze-dataset/Gaze360/Image', type=str)
    parser.add_argument('--gaze360label_dir', default='/home/wzw/gaze-dataset/Gaze360/Label/train.label', type=str)
    parser.add_argument('--output', default='/home/wzy/L2CS-Net/output/snapshots', type=str)
    parser.add_argument('--snapshot', default='', type=str)
    parser.add_argument('--gpu', dest='gpu_id', default='1', type=str)
    parser.add_argument('--num_epochs', default=100, type=int)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--arch', default='ResNet50', type=str)
    parser.add_argument('--alpha', default=1, type=float)
    parser.add_argument('--lr', default=0.00001, type=float)
    # ---- Added hyperparameters ----
    parser.add_argument('--grl_lambda', default=0.01, type=float,
                        help='Target GRL reversal strength; linearly warmed up over the first 10 epochs')
    parser.add_argument('--grl_warmup', default=30, type=int,
                        help='Number of epochs for the linear GRL lambda warmup')
    parser.add_argument('--grad_clip',default=1.0,type=float,
                        help='Gradient clipping norm bound; 0 disables clipping')
    return parser.parse_args()


def get_ignored_params(model):
    b = [model.conv1, model.bn1, model.fc_finetune]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            if 'bn' in module_name:
                module.eval()
            for name, param in module.named_parameters():
                yield param


def get_non_ignored_params(model):
    b = [model.layer1, model.layer2, model.layer3, model.layer4]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            if 'bn' in module_name:
                module.eval()
            for name, param in module.named_parameters():
                yield param


def get_fc_params(model):
    b = [model.yaw_head, model.pitch_head]
    for i in range(len(b)):
        for module_name, module in b[i].named_modules():
            for name, param in module.named_parameters():
                yield param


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
            print('Invalid arch, using ResNet50.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'
    return model, pre_url


def inter_view_decorrelation_loss(f_detail, f_global):
    B, C, H, W = f_detail.shape
    fg = f_detail.view(B, C, -1)
    fn = f_global.view(B, C, -1)
    cos_sim = F.cosine_similarity(fg, fn, dim=2)
    return cos_sim.abs().mean()


def gate_sparsity_loss(gate):
    return gate.mean()


# ============================================================================
# Main training loop
# ============================================================================
if __name__ == '__main__':
    args = parse_args()
    cudnn.enabled = True
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    gpu = select_device(args.gpu_id, batch_size=args.batch_size)
    alpha = args.alpha
    output = args.output

    transformations = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # ---- Model ----
    model, pre_url = getArch_weights(args.arch, 90)
    if args.snapshot == '':
        load_filtered_state_dict(model, model_zoo.load_url(pre_url))
    else:
        saved_state_dict = torch.load(args.snapshot)
        model.load_state_dict(saved_state_dict)
    model.cuda(gpu)

    # ---- Added 3: adversary head ----
    # in_features taken from the main head to keep them consistent (ResNet50 = 2048)
    adversary_head = GazeAdversaryHead(model.yaw_head.in_features, bins=90)
    adversary_head.cuda(gpu)

    # ---- Data ----
    dataset = Gaze360(args.gaze360label_dir, args.gaze360image_dir, transformations, 180, 4)
    print('Loading data.')
    train_loader_gaze = DataLoader(
        dataset=dataset, batch_size=int(batch_size),
        shuffle=True, num_workers=4, pin_memory=True)
    torch.backends.cudnn.benchmark = True

    summary_name = '{}_{}'.format('L2CS-gaze360-grl-', int(time.time()))
    output = os.path.join(output, summary_name)
    if not os.path.exists(output):
        os.makedirs(output)

    criterion = nn.CrossEntropyLoss().cuda(gpu)
    reg_criterion = nn.MSELoss().cuda(gpu)
    softmax = nn.Softmax(dim=1).cuda(gpu)
    idx_tensor = [idx for idx in range(90)]
    idx_tensor = Variable(torch.FloatTensor(idx_tensor)).cuda(gpu)

    # ---- Added 4: adversary head params in the optimizer ----
    optimizer_gaze = torch.optim.Adam([
        {'params': get_ignored_params(model), 'lr': 0},
        {'params': get_non_ignored_params(model), 'lr': args.lr},
        {'params': get_fc_params(model), 'lr': args.lr},
        {'params': adversary_head.parameters(), 'lr': args.lr},   # added
    ], args.lr)

    configuration = (f"\ntrain config, gpu={args.gpu_id}, batch={batch_size}, "
                     f"arch={args.arch}, grl_lambda={args.grl_lambda}, "
                     f"grl_warmup={args.grl_warmup}\n"
                     f"Start Gaze360 training, loader={len(train_loader_gaze)}\n")
    print(configuration)

    for epoch in range(num_epochs):
        # ---- Added 5: GRL lambda schedule (linear warmup) ----
        grl_lambda = args.grl_lambda * min(1.0, (epoch + 1) / args.grl_warmup)

        sum_loss_pitch = sum_loss_yaw = iter_gaze = 0

        for i, (images_gaze, labels_gaze, cont_labels_gaze, name) in enumerate(train_loader_gaze):
            images_gaze = Variable(images_gaze).cuda(gpu)
            label_pitch_gaze = Variable(labels_gaze[:, 0]).cuda(gpu)
            label_yaw_gaze = Variable(labels_gaze[:, 1]).cuda(gpu)
            label_pitch_cont = Variable(cont_labels_gaze[:, 0]).cuda(gpu)
            label_yaw_cont = Variable(cont_labels_gaze[:, 1]).cuda(gpu)

            # ---- Fixed: model returns 8 values; unpacking 6 used to raise ----
            pitch, yaw, mask_detail, gate, f_detail, f_global, _, _ = model(images_gaze)

            # ---- Main loss (same as the original) ----
            loss_pitch = criterion(pitch, label_pitch_gaze)
            loss_yaw = criterion(yaw, label_yaw_gaze)

            pitch_pred = torch.sum(softmax(pitch) * idx_tensor, 1) * 4 - 180
            yaw_pred = torch.sum(softmax(yaw) * idx_tensor, 1) * 4 - 180
            loss_pitch += alpha * reg_criterion(pitch_pred, label_pitch_cont)
            loss_yaw += alpha * reg_criterion(yaw_pred, label_yaw_cont)

            # ---- Decoupling + sparsity (same as the original) ----
            loss_decouple = inter_view_decorrelation_loss(f_detail, f_global)
            loss_sparse = gate_sparsity_loss(gate)
            loss_aux = 10 * loss_decouple + 5 * loss_sparse

            # ==================================================================
            # Added 6: adversarial path
            #   f_global -> GRL (gradient reversal) -> adversary head -> gaze loss
            #   Adversary head gets normal grads (predicts); f_global gets reversed grads (hides).
            # ==================================================================
            f_global_grl = grad_reverse(f_global, lambda_=grl_lambda)
            adv_pitch, adv_yaw = adversary_head(f_global_grl)

            adv_pitch_pred = torch.sum(softmax(adv_pitch) * idx_tensor, 1) * 4 - 180
            adv_yaw_pred = torch.sum(softmax(adv_yaw) * idx_tensor, 1) * 4 - 180
            loss_adv_pitch = criterion(adv_pitch, label_pitch_gaze) \
                + alpha * reg_criterion(adv_pitch_pred, label_pitch_cont)
            loss_adv_yaw = criterion(adv_yaw, label_yaw_gaze) \
                + alpha * reg_criterion(adv_yaw_pred, label_yaw_cont)
            loss_adv = loss_adv_pitch + loss_adv_yaw

            # ---- Combined backward (loss_adv added) ----
            sum_loss_pitch += loss_pitch
            sum_loss_yaw += loss_yaw

            loss_seq = [loss_pitch, loss_yaw, loss_aux, loss_adv]
            grad_seq = [torch.tensor(1.0).cuda(gpu) for _ in range(len(loss_seq))]
            optimizer_gaze.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_seq, grad_seq)
            # Gradient clipping: keep reversed gradients from exploding
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                torch.nn.utils.clip_grad_norm_(adversary_head.parameters(), args.grad_clip)
            optimizer_gaze.step()

            iter_gaze += 1

            if (i + 1) % 100 == 0:
                print('Epoch [%d/%d], Iter [%d/%d] '
                      'Yaw %.4f, Pitch %.4f, Decouple %.4f, Sparse %.4f, Adv %.4f, GRL-lambda %.4f'
                      % (epoch + 1, num_epochs, i + 1, len(dataset) // batch_size,
                         sum_loss_yaw / iter_gaze, sum_loss_pitch / iter_gaze,
                         loss_decouple.item(), loss_sparse.item(),
                         loss_adv.item(), grl_lambda))

        if epoch % 1 == 0 and epoch < num_epochs:
            print('Taking snapshot...',
                  torch.save(model.state_dict(),
                             output + '/_epoch_' + str(epoch + 1) + '.pkl'))
            # Also save the adversary head for reuse (not needed for inference diagnostics)
            torch.save(adversary_head.state_dict(),
                       output + '/adversary_head_epoch_' + str(epoch + 1) + '.pkl')
