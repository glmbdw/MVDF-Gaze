import os
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ================== Model definition ==================
import torchvision
import math

class ChannelBranch(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.gap(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return y

class SpatialBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        y = torch.cat([avg_out, max_out], dim=1)
        y = self.conv(y)
        return y

class MVFDA(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        self.channel_attn = ChannelBranch(in_channels, reduction)
        self.spatial_attn = SpatialBranch()
    def forward(self, x):
        ch = self.channel_attn(x)
        sp = self.spatial_attn(x)
        mask_detail = torch.sigmoid(ch + sp)
        f_detail = x * mask_detail
        f_global = x * (1.0 - mask_detail)
        return f_detail, f_global, mask_detail

class CFAF(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.lam = nn.Parameter(torch.tensor(0.1))
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, 3, padding=1),
            nn.Sigmoid()
        )
    def forward(self, f_detail, f_global):
        gate = self.conv(torch.cat([f_detail, f_global], dim=1))
        f_extra = f_global * gate
        f_fused = self.lam * f_extra + f_detail
        return f_fused, gate

class MVDFGaze(nn.Module):
    def __init__(self, block, layers, num_bins):
        self.inplanes = 64
        super(MVDFGaze, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        in_planes = 512 * block.expansion
        self.mv_fda = MVFDA(in_planes, reduction=16)
        self.cfaf = CFAF(in_planes)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.yaw_head = nn.Linear(in_planes, num_bins)
        self.pitch_head = nn.Linear(in_planes, num_bins)
        self.fc_finetune = nn.Linear(in_planes + 3, 3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        f_detail, f_global, mask_detail = self.mv_fda(x)
        f_fused, gate = self.cfaf(f_detail, f_global)

        v_fused = self.avgpool(f_fused).view(x.size(0), -1)
        v_gaze_only = self.avgpool(f_detail).view(x.size(0), -1)

        yaw_logits = self.yaw_head(v_fused)
        pitch_logits = self.pitch_head(v_fused)
        yaw_logits_detail = self.yaw_head(v_gaze_only)
        pitch_logits_detail = self.pitch_head(v_gaze_only)

        return pitch_logits, yaw_logits, mask_detail, gate, f_detail, f_global, \
               pitch_logits_detail, yaw_logits_detail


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


# ================== Visualization core ==================
def visualize_decoupling_mask(model, image_path, device='cuda', save_path='decoupling_mask_vis.png'):
    """
    Visualise the decoupling mask M_D produced by MV-FDA and save it
    to save_path.
    """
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
        mask_detail = outputs[5]                        # [1, C, H, W] with H=W=14 (layer4 output)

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
    print(f"Visualization saved to {save_path}")

    return attn_map, overlay


# ================== Main entry ==================
if __name__ == '__main__':
    import argparse
    import glob

    parser = argparse.ArgumentParser(description='Batch visualise the decoupling mask M_D for every image in a directory')
    parser.add_argument('--snapshot', type=str,default='/home/wzy/L2CS-Net/output/snapshots/L2CS-gaze360-grl-_1789816137/_epoch_100.pkl',
                        help='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-gaze360-_1782108357/_epoch_79.pkl')
    parser.add_argument('--input_dir', type=str,default='/home/wzw/gaze-dataset/Gaze360/Image/test/Face',
                        help='/home/wzw/gaze-dataset/Gaze360/Image/test/Face')
    parser.add_argument('--output_dir', type=str, default='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/vis_results_GRL_non',
                        help='/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/vis_results_GRL_non')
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
        # Also match uppercase extensions
        image_paths.extend(glob.glob(os.path.join(args.input_dir, f'*.{ext.upper()}')))

    # Deduplicate (case variants may repeat)
    image_paths = list(set(image_paths))
    if len(image_paths) == 0:
        print(f"No images matched the requested extensions; supported: {args.ext}")
        exit(1)

    print(f"Found {len(image_paths)} images, starting...")

    success_cnt = 0
    for idx, img_path in enumerate(image_paths, 1):
        filename = os.path.basename(img_path)
        name_without_ext = os.path.splitext(filename)[0]
        save_path = os.path.join(args.output_dir, f'{name_without_ext}_vis.png')
        try:
            print(f"[{idx}/{len(image_paths)}] Processing {filename} ...")
            visualize_decoupling_mask(model, img_path, device, save_path)
            success_cnt += 1
        except Exception as e:
            print(f"  Error: failed while processing {filename} - {e}")

    print(f"Done. {success_cnt}/{len(image_paths)} succeeded. Results in {args.output_dir}")