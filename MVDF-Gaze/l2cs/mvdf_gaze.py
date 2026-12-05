# -*- coding: utf-8 -*-
"""MVDF-Gaze: Multi-View Feature Disentanglement and Fusion gaze estimation network.

Architecture of the paper (Sec. III):

    face image -> face encoder (ResNet-50) -> shared feature F
    MV-FDA (Sec. III-B)  -> M_D, F_D = F * M_D, F_G = F * (1 - M_D)      (Eq. 1-4)
    CFAF   (Sec. III-C)  -> M_F = sigmoid(Phi([F_D; F_G]))               (Eq. 5)
                            F_MV = lam * (F_G * M_F) + F_D               (Eq. 6-7)
    heads                -> binned yaw / pitch logits (L2CS-Net style,
                            expectation-based angle recovery)

A detail-only reference branch (F_D through the same heads) is kept for the
fusion non-degradation constraint L_fut (Sec. III-D).

Checkpoint compatibility
------------------------
``MVDFGaze.load_state_dict`` transparently remaps checkpoints produced by the
pre-rename code base, whose keys used ``fda.*`` / ``future_map.*`` /
``fc_yaw_gaze.*`` / ``fc_pitch_gaze.*`` / ``fc_finetune.*``.
"""

import math

import torch
import torch.nn as nn

__all__ = ['MVDFGaze', 'MVFDA', 'CFAF', 'ChannelBranch', 'SpatialBranch',
           'remap_legacy_state_dict', 'LEGACY_KEY_MAP']

#: (legacy prefix, current prefix) applied by :func:`remap_legacy_state_dict`.
LEGACY_KEY_MAP = (
    ('fda.channel_attn.fc.', 'mv_fda.channel_branch.mlp.'),
    ('fda.spatial_attn.', 'mv_fda.spatial_branch.'),
    ('fda.', 'mv_fda.'),
    ('future_map.gamma', 'cfaf.lam'),
    ('future_map.conv.', 'cfaf.gate_net.'),
    ('future_map.', 'cfaf.'),
    ('fc_yaw_gaze.', 'yaw_head.'),
    ('fc_pitch_gaze.', 'pitch_head.'),
)

#: Legacy keys that have no counterpart in MVDF-Gaze and are dropped on load.
LEGACY_DROPPED_PREFIXES = ('fc_finetune.',)


def remap_legacy_state_dict(state_dict):
    """Rename legacy checkpoint keys to the current MVDF-Gaze parameter names.

    Safe to call on an already-current state dict: non-matching keys pass
    through unchanged.
    """
    remapped = {}
    for key, value in state_dict.items():
        if key.startswith('module.'):          # unwrap DataParallel
            key = key[len('module.'):]
        if key.startswith(LEGACY_DROPPED_PREFIXES):
            continue
        new_key = key
        for old_prefix, new_prefix in LEGACY_KEY_MAP:
            if new_key.startswith(old_prefix):
                new_key = new_prefix + new_key[len(old_prefix):]
                break
        remapped[new_key] = value
    return remapped


class ChannelBranch(nn.Module):
    """Channel branch of MV-FDA (Eq. 1).

    Global average pooling followed by a two-layer bottleneck MLP
    (reduction ratio ``r = 16``, ReLU in between, no bias), producing a
    channel response ``c`` of shape ``(B, C, 1, 1)``.
    """

    def __init__(self, in_channels, reduction=16):
        super(ChannelBranch, self).__init__()
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
        )

    def forward(self, f):
        b, c, _, _ = f.size()
        descriptor = self.gap(f).view(b, c)               # (B, C)
        response = self.mlp(descriptor).view(b, c, 1, 1)  # (B, C, 1, 1)
        return response


class SpatialBranch(nn.Module):
    """Spatial branch of MV-FDA (Eq. 2).

    Channel-wise max/avg descriptors are concatenated into a two-channel
    tensor and convolved by a single ``3 x 3`` kernel, producing the spatial
    response ``s`` of shape ``(B, 1, H, W)``.
    """

    def __init__(self):
        super(SpatialBranch, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)

    def forward(self, f):
        avg_out = torch.mean(f, dim=1, keepdim=True)          # (B, 1, H, W)
        max_out, _ = torch.max(f, dim=1, keepdim=True)        # (B, 1, H, W)
        descriptor = torch.cat([avg_out, max_out], dim=1)     # (B, 2, H, W)
        return self.conv(descriptor)                          # (B, 1, H, W)


class MVFDA(nn.Module):
    """Multi-View Feature Disentanglement Attention (Sec. III-B, Eq. 1-4).

    Estimates the decoupling mask ``M_D = sigmoid(c + s)`` and decomposes the
    shared feature ``F`` into the detail-oriented view ``F_D = F * M_D`` and
    the global-context view ``F_G = F * (1 - M_D)``.
    """

    def __init__(self, in_channels, reduction=16):
        super(MVFDA, self).__init__()
        self.channel_branch = ChannelBranch(in_channels, reduction)
        self.spatial_branch = SpatialBranch()

    def forward(self, f):
        channel_response = self.channel_branch(f)     # (B, C, 1, 1)
        spatial_response = self.spatial_branch(f)     # (B, 1, H, W)
        mask_detail = torch.sigmoid(channel_response + spatial_response)

        f_detail = f * mask_detail
        f_global = f * (1.0 - mask_detail)
        return f_detail, f_global, mask_detail


class CFAF(nn.Module):
    """Complementary Feature Adaptive Fusion (Sec. III-C, Eq. 5-7).

    The two views are concatenated along channels and passed through the
    gating network ``Phi`` (three ``3 x 3`` convolutions, ReLU after the first
    two, Sigmoid at the end). The pixel-wise fusion gate ``M_F`` selects where
    the global-context view is injected; the learnable scalar ``lam``
    (initialised to 0.1) sets the overall injection strength:

        F_MV = lam * (F_G * M_F) + F_D
    """

    def __init__(self, in_channels):
        super(CFAF, self).__init__()
        self.lam = nn.Parameter(torch.tensor(0.1))
        self.gate_net = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, f_detail, f_global):
        gate = self.gate_net(torch.cat([f_detail, f_global], dim=1))
        f_mv = self.lam * (f_global * gate) + f_detail
        return f_mv, gate


class MVDFGaze(nn.Module):
    """MVDF-Gaze network: face encoder + MV-FDA + CFAF + yaw/pitch heads."""

    def __init__(self, block, layers, num_bins):
        super(MVDFGaze, self).__init__()
        self.inplanes = 64

        # ---- face encoder (ResNet-50 by default) ----
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ---- multi-view feature disentanglement and adaptive fusion ----
        in_planes = 512 * block.expansion
        self.mv_fda = MVFDA(in_planes, reduction=16)
        self.cfaf = CFAF(in_planes)

        # ---- prediction heads ----
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.yaw_head = nn.Linear(512 * block.expansion, num_bins)
        self.pitch_head = nn.Linear(512 * block.expansion, num_bins)

        self._init_weights()

        # Zero-initialise the last convolution of the gating network Phi so
        # that M_F = sigmoid(0) = 0.5 (neutral gate) at the start of training.
        # Must run after the global Conv initialisation above.
        last_gate_conv = self.cfaf.gate_net[-2]      # last Conv2d (then Sigmoid)
        nn.init.zeros_(last_gate_conv.weight)
        nn.init.zeros_(last_gate_conv.bias)

    def _init_weights(self):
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
        # face encoder
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # MV-FDA: decompose the shared feature into two complementary views
        f_detail, f_global, mask_detail = self.mv_fda(x)

        # CFAF: adaptively fuse the two views into the multi-view feature
        f_mv, gate = self.cfaf(f_detail, f_global)

        # main branch: fused multi-view feature
        pooled_mv = self.avgpool(f_mv).view(x.size(0), -1)
        yaw_logits = self.yaw_head(pooled_mv)
        pitch_logits = self.pitch_head(pooled_mv)

        # detail-only reference branch (fusion non-degradation constraint L_fut)
        pooled_detail = self.avgpool(f_detail).view(x.size(0), -1)
        yaw_logits_detail = self.yaw_head(pooled_detail)
        pitch_logits_detail = self.pitch_head(pooled_detail)

        return (pitch_logits, yaw_logits, mask_detail, gate,
                f_detail, f_global, pitch_logits_detail, yaw_logits_detail)

    def load_state_dict(self, state_dict, strict=True):
        """Load a checkpoint, remapping legacy pre-rename keys if necessary."""
        return super(MVDFGaze, self).load_state_dict(
            remap_legacy_state_dict(state_dict), strict=strict)
