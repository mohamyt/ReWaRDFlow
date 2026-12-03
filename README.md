# ReWaRDFlow

**Re**tinal **Wa**ves for Pre-Training Artificial Neural Networks Mimicking **R**eal Prenatal **D**evelopment in Optical **Flow**.

This repository contains the code for our study of retinal-wave pre-training for optical flow titled '[Learning Optical Flow from Retinal Waves](https://openreview.net/forum?id=bKYl7QRdd2)'.

In Learning Optical Flow from Retinal Waves, we study whether simulated retinal activity helps a neural network learn to estimate motion. We generate retinal wave sequences and pre-train UFlow on pairs of frames without ground-truth flow. We evaluate the pre-trained model on MPI Sintel, FlyingChairs, and KITTI 2015 before fine-tuning. We then vary the amount of labeled data and compare fine-tuning with training from scratch. The pre-trained model captures some motion in natural videos before fine-tuning. Retinal-wave pre-training improves performance over training from scratch in several settings.

Built on top of [UFlow](https://github.com/google-research/google-research/tree/master/uflow) (Jonschkowski et al., ECCV 2020), adapted for Python 3.12 and TensorFlow 2.18.

---

## Overview

![ReWaRDFlow pipeline for retinal wave generation, UFlow pre-training, fine-tuning, and evaluation](figures/pipeline.png)

---

## Requirements

- This repository was developed for use with a SLURM cluster with GPU nodes
- `module load python/3.12-conda` (or equivalent Python 3.12 + conda environment)
- ~800 GB of storage recommended (datasets + TFRecord conversion of the datasets + checkpoints)
- TensorFlow 2.18 (installed via the conda environment — do **not** pip-install it separately)

### Environment setup (login node only)

```bash
module load python/3.12-conda
mamba env create -f pre-training/environment.yml -p /path/to/your/env
```

The same environment works for both pre-training and fine-tuning.

Before running anything, edit the path variables at the top of each SLURM script (`WOODY`, `HPC`, `ENV_PREFIX`) to match your storage layout.

---

## Phase 1 — Retinal wave pre-training

### 1. Generate or obtain the retinal wave dataset

Compile the simulator in `retinal-wave-simulator/` and run it to produce a directory of numbered scene folders, each containing sequential PNG frames. Zip the top-level folder:

```bash
zip -r scenes.zip all_scenes/
```

Place `scenes.zip` on your storage and update `ZIP` in `setup_rwave_dataset.slurm`.

### 2. Convert to TFRecords

```bash
sbatch pre-training/setup_rwave_dataset.slurm
```

This extracts the zip, converts PNG frame pairs to TFRecords using `uflow.misc.convert_image_folders_to_dataset`, and writes them to `OUT_DS` (set in the script).

### 3. Pre-train

```bash
# Edit CUSTOM_DS (output of step 2), CKPT, and ENV_PREFIX inside the file
sbatch pre-training/pretrain.slurm
```

Key hyperparameters:

| Parameter | Value |
|-----------|-------|
| `weight_census` | 1.25 |
| `weight_smooth1` | ≤ 0.5 |
| `weight_smooth2` | ≤ 0.1 |
| `weight_selfsup` | 1.0 |
| `selfsup_after_num_steps` | 50 000 |
| `gpu_learning_rate` | 5e-5 |
| `height` / `width` | 256 |

> **Important:** Use low smoothness weights for retinal wave pre-training. The census loss alone suppresses flow on inactive pixels; high smoothness weights oppose this.

Checkpoints are saved every 1 000 steps; milestone checkpoints (preserved permanently) are saved every 50 000 steps to `checkpoint_dir/milestones/`.

### 4. Inspect pre-training

```bash
sbatch pre-training/test_infer_rwave.slurm    # inference on retinal wave frames
sbatch pre-training/test_infer_sintel.slurm   # zero-shot Sintel quality check
```

---

## Phase 2 — Fine-tuning

### 1. Prepare datasets

```bash
cd fine-tuning/
sbatch setup_sintel.slurm           # MPI Sintel clean (~11 GB)
sbatch setup_chairs.slurm           # FlyingChairs (~15 GB)
sbatch setup_kitti_train.slurm      # KITTI raw multi-view (~20 GB)
sbatch setup_kitti2015_eval.slurm   # KITTI 2015 with GT flow (~2 GB)
```

### 2. (Optional) Create data-efficiency subsets

To run experiments with fractions of the training data (1 / 2 / 5 / 10 / 25 / 50 %):

```bash
# Edit source and output paths inside the script
sbatch fine-tuning/create_de_subsets.slurm
```

This writes subset TFRecord files (e.g. `de_tfrecords/sintel/5pct/`) that can be passed directly to `--train_on`. Do **not** use `--data_fraction`
IMPORTANT: it causes all fractions to sample ~94% of the data due to the shuffle-repeat interaction, so it is best not to use this method and split the image pairs manually in the same format as the retinal waves dataset (subdirectories named 0, 1, ... with consecutive images in each of the subdirectories), and use the same TFRecord conversion method for a retinal wave dataset regardless of whether it is Sintel, FlyingChairs, KITTI, RWave, or another custom dataset.

### 3. Fine-tune

```bash
# Set RWAVE_CKPT to your pre-trained checkpoint directory.
# Leave empty and set --from_scratch=true for the scratch baseline.
sbatch fine-tuning/finetune_sintel.slurm
sbatch fine-tuning/finetune_chairs.slurm
sbatch fine-tuning/finetune_kitti.slurm
```

Key fine-tuning hyperparameters:

| Parameter | Value |
|-----------|-------|
| `gpu_learning_rate` | 5e-5 (constant) |
| `batch_size` | 4 |
| `weight_census` | 1.25 |
| `weight_smooth1` | 2.0 |
| `weight_smooth2` | 0.0 |
| `smoothness_edge_constant` | 150 |
| `weight_selfsup` | 2.0 |
| `selfsup_after_num_steps` | 0 |
| `selfsup_ramp_up_steps` | 1 |
| `height` / `width` | 256 |

### 4. Evaluate

```bash
# Set LABEL (model name) and CKPT_DIR inside the script
sbatch fine-tuning/eval_model.slurm
```

Results are appended to `eval_results.csv`:

```
label, steps_k, sintel_epe, chairs_epe, kitti_epe
```

Run once per checkpoint and collect results across models for comparison.

### 5. Generate visual results

```bash
# Sintel — 4-panel strips: img1 | img2 | predicted flow | GT flow
conda run -p $ENV python fine-tuning/infer_sintel_supervisor.py \
    --checkpoint_dir=<ckpt> --tfrecord_dir=<sintel_tf> --output_dir=<out>

# FlyingChairs
conda run -p $ENV python fine-tuning/infer_chairs.py \
    --checkpoint_dir=<ckpt> --tfrecord_dir=<chairs_test_tf> --output_dir=<out>

# KITTI 2015
conda run -p $ENV python fine-tuning/infer_kitti2.py \
    --checkpoint_dir=<ckpt> --kitti_eval_dir=<kitti2015_tf> --output_dir=<out>
```

---

## Optical flow dataset and pretrained models
This [Zenodo record](https://zenodo.org/records/24749338) accompanies the study Learning Optical Flow from Retinal Waves. The images.zip archive contains approximately 2 million frames (256 × 256 pixels) grouped into about 40,000 sequences of simulated wave activity in the developing retina. The pretrain.zip archive contains UFlow model checkpoints from different stages of self-supervised optical flow training on pairs of retinal-wave frames.

## Technical notes

### Checkpoint restore (TF 2.18 / Keras 3)

The standard `checkpoint.restore().expect_partial()` silently fails under Keras 3 because the object graph no longer matches between save and restore. All inference and evaluation scripts in this codebase use a manual restore: a warm-up inference call materialises the model variables, then each weight tensor is loaded by name from the checkpoint reader and assigned directly via `.assign()`.

### Milestone checkpoints

Training saves a regular checkpoint every `epoch_length` steps (default 1 000), keeping only the most recent (`max_to_keep=1`). Every 50 000 steps a milestone checkpoint is additionally saved to `checkpoint_dir/milestones/` and kept indefinitely (`max_to_keep=10`). Use `save_final_milestone.py` to manually preserve the final checkpoint of a job that was terminated early by walltime.

### Data fraction bug

`dataset.shuffle(N).take(K).repeat()` with `reshuffle_each_iteration=True` (TF default) draws a new random subset each epoch. All fraction values end up sampling ~94% of the data. The fix used here is pre-built TFRecord subset files — the fraction is baked into the dataset, not sampled at runtime.

---

## Attribution

The UFlow packages and dataset conversion scripts are adapted from:

> **UFlow** — Google Research  
> <https://github.com/google-research/google-research/tree/master/uflow>  
> Jonschkowski et al., "What Matters in Unsupervised Optical Flow", ECCV 2020  
> License: [Apache 2.0](LICENSES/Apache-2.0.txt)

The original ReWaRDFlow code is available under the [MIT License](LICENSE).
The [retinal wave simulator](retinal-wave-simulator/) comes from
[Benjamin Cappell's repository](https://github.com/BennyCa/Retinal-Wave-Simulator)
and includes its [GPLv3 license](retinal-wave-simulator/LICENSE).
See [ATTRIBUTION.md](ATTRIBUTION.md) for component scope and UFlow modifications.

---

## Citation

Cite UFlow for the optical flow implementation and ReWaRD for the pre-training
hypothesis. Cite [Cappell's simulator archive](https://doi.org/10.5281/zenodo.8150777)
for the simulator and [Godfrey and Swindale (2007)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2098868/)
for the retinal wave model.

```bibtex
@inproceedings{Taha2026rwave,
    title={Learning Optical Flow from Retinal Waves},
    author={Taha, Mohammed and {{\"O}zer}, Mert and German, Alexander and Egger, Bernhard},
    booktitle={UniReps: 4th Edition of the Workshop on Unifying Representations in Neural Models},
    year={2026},
    url={https://openreview.net/forum?id=bKYl7QRdd2}
}

@inproceedings{jonschkowski2020matters,
    title     = {What Matters in Unsupervised Optical Flow},
    author    = {Jonschkowski, Rico and Stone, Austin and Barron, Jonathan T and Gordon, Ariel and Konolige, Kurt and Angelova, Anelia},
    booktitle = {European Conference on Computer Vision (ECCV)},
    year      = {2020}
}

@inproceedings{cappell2023reward,
    title={ReWaRD: Retinal Waves for Pre-Training Artificial Neural Networks Mimicking Real Prenatal Development}, 
    author={Benjamin Cappell and Andreas Stoll and Williams Chukwudi Umah and Bernhard Egger},
    year={2023},
    booktitle={Proceedings of the Workshop on Unifying Representations in Neural Models (UniReps 2023) at NeurIPS 2023}
}
```
