# Object-centric learning with developmental constraints

Based on the official STEVE code (Singh et al., NeurIPS 2022): https://github.com/singhgautam/steve

Branches: `master` is the original STEVE code, `phase1` is Phase 1 (this README), `phase2` is added later.

## Phase 1: STEVE on MOVi-A (64x64)

| Dataset | Model | Input | FG-ARI |
|---|---|---|---|
| MOVi-A (100 validation videos) | STEVE | 64x64 | **54.9** |

FG-ARI is on a 0-100 scale, computed by `eval_fgari_video.py` (from the authors' `evaluate` branch) over 6-frame clips, with the background excluded. This is a single run (seed 0), so the number may vary by a few points across seeds.

### Environment
Kaggle notebook, Python 3.13, 2 GPUs (data-parallel). Extra packages: `moviepy`, `tensorboard`, `tensorflow_datasets` (preinstalled on Kaggle).

### 1. Data
The 64x64 variant of MOVi-A is not published, so the 128x128 version is downloaded and resized to 64x64 when saved.

Changes made to the authors' scripts:
- `download_movi.py`: frames resized with `transforms.Resize(64)`, and the download stops after 2000 videos.
- `download_movi_with_masks.py`: frames resized the same way, masks resized to 64x64 with nearest-neighbour interpolation, and the download stops after 100 videos.

```
python download_movi.py --level a --split train --image_size 128 --out_path movi_a/train
python download_movi_with_masks.py --level a --split validation --image_size 128 --out_path eval_data
```

Training uses the 70/15/15 split built into `data.py` (1400 train videos used for training). Evaluation uses the 100 videos in `eval_data`.

### 2. Training
```
python train.py --image_size 64 --data_path "movi_a/train/*" --batch_size 24 \
  --epochs 30 --lr_warmup_steps 2100 --tau_steps 2100 --lr_half_life 17500 \
  --log_path logs_p1 --checkpoint_path none.pt.tar
```
- 30 epochs x 466 steps = about 14k steps (the original recipe uses 200k steps at 128x128).
- Warmup, temperature and LR-decay steps are scaled to the shorter run. All other hyperparameters are the defaults in `train.py`.
- About 4.5 minutes per epoch on 2 GPUs.
- Resuming: `train.py` saves `checkpoint.pt.tar` in `logs_p1/<timestamp>/` after every epoch. Re-run the same command with `--checkpoint_path` pointing to that file.

### 3. Evaluation
```
python eval_fgari_video.py --image_size 64 --data_path "eval_data/*" \
  --trained_model_paths logs_p1/<timestamp>/best_model.pt --batch_size 8
```
The last printed `FG-ARI MEAN` is the reported number.

### Notes and limitations
- Shorter training and lower resolution than the paper, so scores are lower than the published ones.
- Single seed.
- `<add anything else, e.g. the best epoch of your final model>`
