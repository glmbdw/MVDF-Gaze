# Legacy code (not maintained)

Historical scripts from earlier iterations of the project, kept only for
reference. They are **not** part of the MVDF-Gaze pipeline described in the
paper, and they are not guaranteed to run.

| File | Original name | What it was |
|---|---|---|
| `train_gaze360_v0.py` | `train.py` | first Gaze360 / MPIIFaceGaze trainer, before the regularisers were introduced |
| `train_mpii.py` | `train_mpii.py` | MPIIFaceGaze leave-one-person-out variant |
| `train_multi_dataset.py` | `train_eth.py` | multi-dataset trainer (Gaze360 / GazeCapture / MPIIFaceGaze) |
| `train_frozen_warmup.py` | `train_frozen.py` | frozen-backbone warm-up experiment; **byte-identical snapshot, does not parse upstream** |
| `train_gaze360_grl.py` | `train_gaze360_grl.py` | abandoned gradient-reversal (adversarial) variant on `F_G` |
| `train_eyediap_v0.py` | `train_eyediap.py` | first EyeDiap 4-fold script, superseded by `../train_eyediap.py` |
| `vis_features_v1.py` | `l2cs/keshihua1.py` | earlier visualisation script with a duplicated model definition |
| `vis_features_v2` | `l2cs/keshihua2` | later visualisation draft (no `.py` suffix in the original) |

The paper-facing versions are `../train_eyediap.py`, `../train_gaze360.py` and
`../l2cs/vis_features.py`.

Identifier names in this folder were renamed mechanically (`L2CS` → `MVDFGaze`,
`fda` → `mv_fda`, ...) only so that the imports still resolve. The logic is
untouched, including its known limitations.
