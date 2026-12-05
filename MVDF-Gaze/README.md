# MVDF-Gaze

**Multi-View Feature Disentanglement and Fusion Network for Gaze Estimation**

This repository contains the reference implementation of *MVDF-Gaze* (FG 2027
submission #102). The code is derived from [L2CS-Net](https://github.com/Ahmednull/L2CS-Net)
(ResNet-50 face encoder + binned yaw/pitch classification) and replaces the
single shared feature space with two complementary functional views and an
adaptive fusion module.

## Method

Given a cropped face image, a ResNet-50 face encoder produces a shared feature
`F`. The two proposed modules then act on it:

**MV-FDA — Multi-View Feature Disentanglement Attention** (Sec. III-B, Eq. 1–4)

```
c  = MLP(GAP(F))                     # channel branch, bottleneck r = 16
s  = Conv3x3([avg_c(F); max_c(F)])   # spatial branch
M_D = sigmoid(c + s)                 # decoupling mask
F_D = F * M_D                        # detail-oriented view
F_G = F * (1 - M_D)                  # global-context view
```

**CFAF — Complementary Feature Adaptive Fusion** (Sec. III-C, Eq. 5–7)

```
M_F = sigmoid(Phi([F_D; F_G]))       # Phi: three 3x3 convs, ReLU, Sigmoid
F_MV = lam * (F_G * M_F) + F_D       # lam: learnable scalar, init 0.1
```

The last convolution of the gating network `Phi` is zero-initialised, so the
gate starts neutral (`M_F = sigmoid(0) = 0.5`) and `F_MV ≈ F_D` at the beginning
of training. `F_MV` is globally average-pooled and fed to two independent
heads that predict yaw and pitch logits (same binned-classification and
expectation-based angle recovery as L2CS-Net).

A **detail-only reference branch** runs `F_D` through the same heads and is used
by the fusion non-degradation constraint `L_fut` (Sec. III-D).

**Objective** (Sec. III-D, Eq. 10–14), for the ablation switch set
`S ⊆ {dec, gate, fut}`:

```
L = L_gaze + 1[dec ∈ S] · beta_dec · L_dec
           + 1[gate ∈ S] · L_gate
           + 1[fut ∈ S]  · beta_fut · L_fut

L_gaze = L_cls + alpha · L_reg
L_dec  = mean |cos(F_D, F_G)|                       beta_dec = 10
L_gate = beta_spa · E[M_F] + beta_bin · E[M_F(1-M_F)]   beta_spa = 1, beta_bin = 2
L_fut  = [l_p - l_p^0]_+ + [l_y - l_y^0]_+           beta_fut = 1
```

MV-FDA and CFAF are frozen for the first `--mvfda_warmup` epochs (default 20)
and no structural regulariser is applied during that warm-up.

## Repository layout

| Path | Description |
|---|---|
| `l2cs/mvdf_gaze.py` | **Model.** `MVDFGaze`, `MVFDA`, `CFAF`, `ChannelBranch`, `SpatialBranch` |
| `l2cs/datasets.py` | Datasets: Gaze360, MPIIFaceGaze, GazeCapture, EyeDiap |
| `l2cs/utils.py` | Device selection, `getArch`, angle/label utilities |
| `l2cs/vis_features.py` | Fig. 5 visualisation: mask `M_D` and views `F_D` / `F_G` / `F_MV` |
| `l2cs/benchmark.py` | Parameter / FLOPs / latency measurement |
| `l2cs/pipeline.py`, `l2cs/vis.py`, `l2cs/results.py` | Real-time demo pipeline |
| `train_eyediap.py` | EyeDiap 4-fold training + all ablations (paper Sec. IV) |
| `train_gaze360.py` | Gaze360 training (warm-up + structural regularisers) |
| `test_gaze360_mpii.py` | Evaluation on Gaze360 / MPIIFaceGaze |
| `test_eyediap.py` | Evaluation on EyeDiap (same fold split as training) |
| `test_gazecapture.py` | Cross-dataset evaluation on GazeCapture |
| `leave_one_out_eval.py` | Aggregates leave-one-out results |
| `diagnose_model.py` | Feature statistics (`M_D`, `M_F`, `lam`, branch energies) |
| `tsne_vis.py` | t-SNE visualisation of the two views |
| `check_gazecapture.py` | GazeCapture sanity check |
| `legacy/` | Superseded scripts, kept for reference (see `legacy/README.md`) |

## Paper symbols ↔ code identifiers

| Paper | Code | Meaning |
|---|---|---|
| MVDF-Gaze | `MVDFGaze` (`l2cs/mvdf_gaze.py`) | the network |
| MV-FDA | `MVFDA` / `self.mv_fda` | multi-view feature disentanglement attention |
| channel branch | `ChannelBranch` / `self.mv_fda.channel_branch` | Eq. 1 |
| spatial branch | `SpatialBranch` / `self.mv_fda.spatial_branch` | Eq. 2 |
| CFAF ("Fusion Block") | `CFAF` / `self.cfaf` | complementary feature adaptive fusion |
| `Phi` | `self.cfaf.gate_net` | gating network (three 3×3 convs) |
| `M_D` | `mask_detail` | decoupling mask |
| `M_F` | `gate` | fusion gate |
| `F_D` | `f_detail` | detail-oriented view |
| `F_G` | `f_global` | global-context view |
| `F_MV` | `f_mv` | multi-view fused feature |
| `lam` | `self.cfaf.lam` | learnable fusion coefficient (init 0.1) |
| `L_dec` | `inter_view_decorrelation_loss` | Eq. 10 |
| `L_gate` (= `L_spa` + `L_bin`) | `fusion_gate_loss` | Eq. 11–12 |
| `L_fut` | inline in the training loop | Eq. 13 |
| yaw / pitch head | `self.yaw_head` / `self.pitch_head` | binned prediction heads |
| detail-only branch | `pitch_logits_detail`, `yaw_logits_detail` | `F_D` through the same heads |

`MVDFGaze.forward` returns the tuple

```
(pitch_logits, yaw_logits, mask_detail, gate,
 f_detail, f_global, pitch_logits_detail, yaw_logits_detail)
```

## Installation

```bash
pip install -e .
```

Dependencies: `torch`, `torchvision`, `opencv-python`, `matplotlib`, `numpy`,
`scipy`, `Pillow`, and [`face_detection`](https://github.com/elliottzheng/face-detection)
(only needed by the real-time pipeline / demo).

## Datasets

| Dataset | Expected layout (see `--help` of each script) |
|---|---|
| EyeDiap | `<image_dir>/<session>/...` + `<label_dir>/p*.label` |
| Gaze360 | `Gaze360/Image/{train,test}/Face` + `<label_dir>/*.label` |
| MPIIFaceGaze | `datasets/MPIIFaceGaze/{Image,Label}` |
| GazeCapture | `GazeCapture/{Image,Label}` |

All scripts accept the dataset roots as command-line arguments; the defaults
inside the scripts point to the internal training machine and should be
overridden.

## Training

EyeDiap, 4-fold cross-validation, full model (all three regularisers):

```bash
python train_eyediap.py \
  --ediimage_dir /path/to/EyeDiap/Image \
  --edilabel_dir /path/to/EyeDiap/Label \
  --output output/snapshots \
  --gpu 0 --num_epochs 80 --batch_size 16 --lr 1e-5 \
  --mvfda_warmup 20
```

Ablation study — the module structure is always kept, only the corresponding
regulariser is switched off:

```bash
python train_eyediap.py ... --no_dec            # only L_gate + L_fut
python train_eyediap.py ... --no_gate           # only L_dec  + L_fut
python train_eyediap.py ... --no_fut            # only L_dec  + L_gate
python train_eyediap.py ... --no_dec --no_gate  # only L_fut
python train_eyediap.py ... --no_dec --no_gate --no_fut   # pure L_gaze
```

Gaze360:

```bash
python train_gaze360.py \
  --gaze360image_dir /path/to/Gaze360/Image \
  --gaze360label_dir /path/to/Gaze360/Label \
  --output output/snapshots \
  --gpu 0 --num_epochs 80 --batch_size 16 --lr 1e-5
```

## Evaluation

```bash
python test_gaze360_mpii.py --dataset gaze360 \
  --snapshot output/snapshots/<run>/_epoch_79.pkl \
  --evalpath evaluation/mvdf-gaze-gaze360 --gpu 0

python test_eyediap.py \
  --snapshot output/snapshots/<run> \
  --evalpath evaluation/mvdf-gaze-eyediap --gpu 0

python test_gazecapture.py \
  --snapshot output/snapshots/<run>/_epoch_79.pkl \
  --evalpath evaluation/mvdf-gaze-gazecapture --gpu 0
```

## Visualisation

```bash
python -m l2cs.vis_features \
  --snapshot output/snapshots/<run>/_epoch_79.pkl \
  --input_dir /path/to/images --output_dir vis_results --gpu 0
```

Produces, per image, the `M_D` heat-map and the `F_D` / `F_G` / `F_MV` response
maps reported in the paper.

## Checkpoints

`MVDFGaze.load_state_dict` transparently remaps checkpoints produced before the
naming clean-up:

| legacy key prefix | current key prefix |
|---|---|
| `fda.channel_attn.fc.` | `mv_fda.channel_branch.mlp.` |
| `fda.spatial_attn.` | `mv_fda.spatial_branch.` |
| `fda.` | `mv_fda.` |
| `future_map.gamma` | `cfaf.lam` |
| `future_map.conv.` | `cfaf.gate_net.` |
| `future_map.` | `cfaf.` |
| `fc_yaw_gaze.` | `yaw_head.` |
| `fc_pitch_gaze.` | `pitch_head.` |
| `fc_finetune.*` | dropped (vestigial layer, not part of MVDF-Gaze) |

`DataParallel` prefixes (`module.`) are stripped automatically, so both wrapped
and unwrapped checkpoints load with `strict=True`.

## Legacy code

`legacy/` keeps the superseded training variants and the earlier visualisation
scripts, renamed only where necessary to stay importable. They are **not**
maintained. `legacy/train_frozen_warmup.py` is a byte-identical snapshot of the
original file, which does not parse in the source tree either.

## Acknowledgement

This codebase builds on [L2CS-Net](https://github.com/Ahmednull/L2CS-Net):

```bibtex
@inproceedings{abdelrahman2022l2cs,
  title     = {L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained Environments},
  author    = {Abdelrahman, Ahmed A. and Hempel, Thorsten and Khalifa, Aly and Al-Hamadi, Ayoub},
  booktitle = {2022 IEEE International Conference on Image Processing (ICIP)},
  year      = {2022}
}
```
