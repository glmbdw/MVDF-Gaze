import os
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.model_zoo as model_zoo
import torch.backends.cudnn as cudnn
import torchvision
from torch.autograd import Variable
from torch.utils.data import DataLoader
from torchvision import transforms

from l2cs import MVDFGaze, select_device, Gaze360, Mpiigaze


def parse_args():
    parser = argparse.ArgumentParser(description='Gaze estimation using L2CSNet.')

    parser.add_argument(
        '--gaze360image_dir',
        dest='gaze360image_dir',
        help='Directory path for Gaze360 images.',
        default='/home/wzw/gaze-dataset/Gaze360/Image',
        type=str)

    parser.add_argument(
        '--gaze360label_dir',
        dest='gaze360label_dir',
        help='Path for Gaze360 train label file.',
        default='/home/wzw/gaze-dataset/Gaze360/Label/train.label',
        type=str)

    parser.add_argument(
        '--gazeMpiimage_dir',
        dest='gazeMpiimage_dir',
        help='Directory path for MPIIFaceGaze images.',
        default='/home/wzw/gaze-dataset/MPIIFaceGaze/Image',
        type=str)

    parser.add_argument(
        '--gazeMpiilabel_dir',
        dest='gazeMpiilabel_dir',
        help='Directory path for MPIIFaceGaze label files.',
        default='/home/wzw/gaze-dataset/MPIIFaceGaze/Label',
        type=str)

    parser.add_argument(
        '--dataset',
        dest='dataset',
        help='gaze360, mpiigaze, mpiifacegaze',
        default='mpiigaze',
        type=str)

    parser.add_argument(
        '--output',
        dest='output',
        help='Path of output models.',
        default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots',
        type=str)

    parser.add_argument(
        '--snapshot',
        dest='snapshot',
        help='Optional path of model snapshot to resume from.',
        default='',
        type=str)

    parser.add_argument(
        '--gpu',
        dest='gpu_id',
        help='GPU device id to use, e.g. 0 or 0,1,2,3',
        default='1',
        type=str)

    parser.add_argument(
        '--num_epochs',
        dest='num_epochs',
        help='Maximum number of training epochs.',
        default=60,
        type=int)

    parser.add_argument(
        '--batch_size',
        dest='batch_size',
        help='Batch size.',
        default=32,
        type=int)

    parser.add_argument(
        '--arch',
        dest='arch',
        help='Network architecture: ResNet18, ResNet34, ResNet50, ResNet101, ResNet152',
        default='ResNet50',
        type=str)

    parser.add_argument(
        '--alpha',
        dest='alpha',
        help='Regression loss coefficient.',
        default=1,
        type=float)

    parser.add_argument(
        '--lr',
        dest='lr',
        help='Base learning rate.',
        default=0.00001,
        type=float)

    parser.add_argument(
        '--fda_warmup',
        dest='fda_warmup',
        help='Epochs before MVFDA/CFAF starts training.',
        default=20,
        type=int)

    parser.add_argument(
        '--num_folds',
        dest='num_folds',
        help='Number of leave-one-person-out folds for MPIIFaceGaze.',
        default=15,
        type=int)

    return parser.parse_args()


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


def get_ignored_params(model):
    model = unwrap_model(model)
    modules = [model.conv1, model.bn1, model.fc_finetune]
    for module in modules:
        for module_name, child in module.named_modules():
            if 'bn' in module_name:
                child.eval()
            for _, param in child.named_parameters():
                yield param


def get_non_ignored_params(model):
    model = unwrap_model(model)
    modules = [model.layer1, model.layer2, model.layer3, model.layer4]
    for module in modules:
        for module_name, child in module.named_modules():
            if 'bn' in module_name:
                child.eval()
            for _, param in child.named_parameters():
                yield param


def get_fc_params(model):
    model = unwrap_model(model)
    modules = [model.yaw_head, model.pitch_head]
    for module in modules:
        for _, child in module.named_modules():
            for _, param in child.named_parameters():
                yield param


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ('state_dict', 'model_state_dict', 'model'):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_filtered_state_dict(model, checkpoint):
    state_dict = extract_state_dict(checkpoint)
    model_dict = model.state_dict()
    filtered = {}

    for key, value in state_dict.items():
        candidates = [key]
        if key.startswith('module.'):
            candidates.append(key[len('module.'):])
        else:
            candidates.append('module.' + key)

        for candidate in candidates:
            if candidate in model_dict and model_dict[candidate].shape == value.shape:
                filtered[candidate] = value
                break

    model_dict.update(filtered)
    model.load_state_dict(model_dict)
    print('Loaded {} matching parameters.'.format(len(filtered)))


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
            print('Invalid architecture. ResNet50 will be used instead.')
        model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], bins)
        pre_url = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'

    return model, pre_url


def inter_view_decorrelation_loss(f_detail, f_global):
    b, c, _, _ = f_detail.shape
    fg = f_detail.view(b, c, -1)
    fn = f_global.view(b, c, -1)

    cos_sim = F.cosine_similarity(fg, fn, dim=2)
    loss_ortho = cos_sim.abs().mean()

    energy_gaze = fg.norm(dim=2).mean()
    energy_nongaze = fn.norm(dim=2).mean()
    loss_balance = (energy_gaze - energy_nongaze).abs() / (
        energy_gaze + energy_nongaze + 1e-8
    )

    return loss_ortho + loss_balance


def build_optimizer(model, lr):
    base_model = unwrap_model(model)
    fda_future_params = list(base_model.mv_fda.parameters()) + list(base_model.cfaf.parameters())

    return torch.optim.Adam([
        {'params': get_ignored_params(model), 'lr': 0, 'name': 'ignored'},
        {'params': get_non_ignored_params(model), 'lr': lr, 'name': 'backbone'},
        {'params': get_fc_params(model), 'lr': lr, 'name': 'fc'},
        {'params': fda_future_params, 'lr': 0, 'name': 'fda'}
    ], lr)


def set_fda_lr(optimizer, lr):
    for param_group in optimizer.param_groups:
        if param_group.get('name') == 'fda':
            param_group['lr'] = lr
            print('MVFDA/CFAF module unfrozen, learning rate set to {}'.format(lr))


def train_one_dataset(args, dataset, output_dir, bins, angle, bin_width, device, use_data_parallel=False):
    model, pre_url = getArch_weights(args.arch, bins)

    if args.snapshot:
        checkpoint = torch.load(args.snapshot, map_location=device)
        load_filtered_state_dict(model, checkpoint)
    else:
        load_filtered_state_dict(model, model_zoo.load_url(pre_url))

    if use_data_parallel:
        model = nn.DataParallel(model)

    model.to(device)

    print('Loading data.')
    train_loader_gaze = DataLoader(
        dataset=dataset,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    torch.backends.cudnn.benchmark = True

    os.makedirs(output_dir, exist_ok=True)

    criterion = nn.CrossEntropyLoss().to(device)
    reg_criterion = nn.MSELoss().to(device)
    softmax = nn.Softmax(dim=1).to(device)
    idx_tensor = torch.arange(bins, dtype=torch.float32).to(device)

    optimizer_gaze = build_optimizer(model, args.lr)

    configuration = (
        '\ntrain configuration, gpu_id={}, batch_size={}, model_arch={}\n'
        'Start training loader={}, output={}\n'
    ).format(args.gpu_id, args.batch_size, args.arch, len(train_loader_gaze), output_dir)
    print(configuration)

    for epoch in range(args.num_epochs):
        if epoch == args.fda_warmup:
            set_fda_lr(optimizer_gaze, args.lr)

        sum_loss_pitch_gaze = 0.0
        sum_loss_yaw_gaze = 0.0
        iter_gaze = 0

        for i, (images_gaze, labels_gaze, cont_labels_gaze, name) in enumerate(train_loader_gaze):
            images_gaze = Variable(images_gaze).to(device)
            labels_gaze = labels_gaze.to(device).long()
            cont_labels_gaze = cont_labels_gaze.to(device).float()

            label_pitch_gaze = Variable(labels_gaze[:, 0])
            label_yaw_gaze = Variable(labels_gaze[:, 1])

            label_pitch_cont_gaze = Variable(cont_labels_gaze[:, 0])
            label_yaw_cont_gaze = Variable(cont_labels_gaze[:, 1])

            pitch, yaw, mask_detail, gate, f_detail, f_global, pitch_logits_detail, yaw_logits_detail = model(images_gaze)

            loss_pitch_gaze = criterion(pitch, label_pitch_gaze)
            loss_yaw_gaze = criterion(yaw, label_yaw_gaze)

            pitch_predicted = torch.sum(softmax(pitch) * idx_tensor, 1) * bin_width - angle
            yaw_predicted = torch.sum(softmax(yaw) * idx_tensor, 1) * bin_width - angle

            loss_reg_pitch = reg_criterion(pitch_predicted, label_pitch_cont_gaze)
            loss_reg_yaw = reg_criterion(yaw_predicted, label_yaw_cont_gaze)

            loss_pitch_gaze = loss_pitch_gaze + args.alpha * loss_reg_pitch
            loss_yaw_gaze = loss_yaw_gaze + args.alpha * loss_reg_yaw

            sum_loss_pitch_gaze += loss_pitch_gaze.item()
            sum_loss_yaw_gaze += loss_yaw_gaze.item()

            if epoch >= args.fda_warmup:
                loss_pitch_only = criterion(pitch_logits_detail, label_pitch_gaze)
                loss_yaw_only = criterion(yaw_logits_detail, label_yaw_gaze)

                pitch_only_predicted = torch.sum(softmax(pitch_logits_detail) * idx_tensor, 1) * bin_width - angle
                yaw_only_predicted = torch.sum(softmax(yaw_logits_detail) * idx_tensor, 1) * bin_width - angle

                loss_pitch_only = loss_pitch_only + args.alpha * reg_criterion(
                    pitch_only_predicted,
                    label_pitch_cont_gaze
                )
                loss_yaw_only = loss_yaw_only + args.alpha * reg_criterion(
                    yaw_only_predicted,
                    label_yaw_cont_gaze
                )

                loss_future_pitch = F.relu(loss_pitch_gaze - loss_pitch_only)
                loss_future_yaw = F.relu(loss_yaw_gaze - loss_yaw_only)
                loss_future = loss_future_pitch + loss_future_yaw

                loss_main = (loss_pitch_gaze + loss_yaw_gaze).detach()
                scale = (loss_main * 0.05) / (loss_future.detach() + 1e-8)
                loss_aux = scale * loss_future

                loss_seq = [loss_pitch_gaze, loss_yaw_gaze, loss_aux]
            else:
                loss_future = None
                loss_seq = [loss_pitch_gaze, loss_yaw_gaze]

            grad_seq = [torch.tensor(1.0, device=device) for _ in range(len(loss_seq))]

            optimizer_gaze.zero_grad(set_to_none=True)
            torch.autograd.backward(loss_seq, grad_seq)
            optimizer_gaze.step()

            iter_gaze += 1

            if (i + 1) % 100 == 0:
                if loss_future is None:
                    print(
                        'Epoch [{}/{}], Iter [{}/{}] Losses: Yaw {:.4f}, Pitch {:.4f}'.format(
                            epoch + 1,
                            args.num_epochs,
                            i + 1,
                            len(dataset) // args.batch_size,
                            sum_loss_yaw_gaze / iter_gaze,
                            sum_loss_pitch_gaze / iter_gaze
                        )
                    )
                else:
                    print(
                        'Epoch [{}/{}], Iter [{}/{}] Losses: Yaw {:.4f}, Pitch {:.4f}, Future {:.4f}'.format(
                            epoch + 1,
                            args.num_epochs,
                            i + 1,
                            len(dataset) // args.batch_size,
                            sum_loss_yaw_gaze / iter_gaze,
                            sum_loss_pitch_gaze / iter_gaze,
                            loss_future.item()
                        )
                    )

        snapshot_path = os.path.join(output_dir, '_epoch_{}.pkl'.format(epoch + 1))
        print('Taking snapshot...')
        torch.save(model.state_dict(), snapshot_path)


if __name__ == '__main__':
    args = parse_args()

    cudnn.enabled = True

    device = select_device(args.gpu_id, batch_size=args.batch_size)
    data_set = args.dataset.lower()

    transformations = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    if data_set == 'gaze360':
        dataset = Gaze360(
            args.gaze360label_dir,
            args.gaze360image_dir,
            transformations,
            180,
            4
        )

        summary_name = '{}_{}'.format('L2CS-gaze360-', int(time.time()))
        output_dir = os.path.join(args.output, summary_name)

        train_one_dataset(
            args=args,
            dataset=dataset,
            output_dir=output_dir,
            bins=90,
            angle=180,
            bin_width=4,
            device=device,
            use_data_parallel=False
        )

    elif data_set in ('mpiigaze', 'mpiifacegaze'):
        folder = os.listdir(args.gazeMpiilabel_dir)
        folder.sort()
        label_paths = [
            os.path.join(args.gazeMpiilabel_dir, item)
            for item in folder
            if os.path.isfile(os.path.join(args.gazeMpiilabel_dir, item))
        ]

        if len(label_paths) < args.num_folds:
            raise ValueError(
                'MPIIFaceGaze label folder has {} files, but num_folds is {}.'.format(
                    len(label_paths),
                    args.num_folds
                )
            )

        summary_name = '{}_{}'.format('L2CS-mpiifacegaze', int(time.time()))
        summary_output = os.path.join(args.output, summary_name)

        for fold in range(args.num_folds):
            print('\nStart MPIIFaceGaze fold {} / {}'.format(fold, args.num_folds - 1))

            dataset = Mpiigaze(
                label_paths,
                args.gazeMpiimage_dir,
                transformations,
                True,
                42,
                fold
            )

            fold_output = os.path.join(summary_output, 'fold{}'.format(fold))

            train_one_dataset(
                args=args,
                dataset=dataset,
                output_dir=fold_output,
                bins=28,
                angle=42,
                bin_width=3,
                device=device,
                use_data_parallel=True
            )

    else:
        raise ValueError('Unsupported dataset: {}'.format(args.dataset))