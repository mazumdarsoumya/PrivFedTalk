# Setup and reproduction

This repository holds the code, configurations and protocol files behind the paper "PrivFedTalk: Personalize Talking Heads Locally, Calibrate Timing, and Measure Federated Utility and Adapter Privacy". The logged results (training traces, per-frame and per-query metrics, analysis files, environment records) are in `results/results.zip`. No audio, no recordings, no generated video of the study speakers, no model weights and no adapters are included. The only pictures of people are the still frames of the paper in `docs/media`.

## Study names

The paper uses plain names. The archives keep the internal codes, because protocol files and hashes refer to them.

| Name in the paper | Code |
|---|---|
| Local adaptation | R7.13 |
| Generator comparison | R8 |
| Adapter ablations | R14 |
| Federated variants | R9-B |
| Backbone transfer | R13-A |
| Local efficacy | R15 |
| Timing calibration | R16 |
| Lip-aperture check | R20, R20-A |
| Phonemes and combination | R22 |
| Adapter linkability | R18 |
| Held-out comparison | R19, R19-A |
| Lag rule against the standard SyncNet offset | R25 (exploratory) |

## What the method does

The MuseTalk 1.5 U-Net, VAE and Whisper encoder stay frozen. A rank-4 LoRA update, scaled by 1/r, is added to the output projection (`attn2.to_out.0`) of the last 10 of the 16 audio cross-attention blocks: 64,000 parameters, 256 kB in FP32. The adapter is trained on the client for 256 AdamW updates (learning rate 1e-4, gradient clipping 1.0) with a masked L1 loss on the lower half of the latent, using 60 s of the target speaker. Each update uses one adjacent frame pair. For deployment the adapter is merged into the weights, so inference cost equals the frozen model.

## Repository layout

```
src/common/                    metric definitions, SyncNet runner, SFace helpers, analysis,
                               historical_r7/ (adapter, loss and training code: r723_extension.py)
src/r7_13_musetalk_lora/       R7.13 runner: adapter training (3 seeds), rendering, scoring (local adaptation)
src/r14_ablation/              R14 one-factor ablations and specificity control
src/comparators/               R8-B LatentSync 1.5 and Wav2Lip rendering (generator comparison)
src/r13_latentsync_lora/       R13-A LoRA on LatentSync 1.5 (transfer study)
src/scoring/                   R8-B, R13-A and R14 CPU scoring orchestrators and analysis
configs/<study>/               PROTOCOL.md and protocol.json for each study (locked settings)
scripts/reproduce_tables.py    rebuilds the paper tables from results.zip on CPU
scripts/compute_complexity.py  parameter and FLOP counts
```

The federated study (R9-B) and the SadTalker arm (R8-A) ran from earlier packages whose source is recorded inside their run folders in `results.zip`. The R15 confirmatory runner, its locked analysis script and the numeric archives are kept private with the cohort file; their SHA-256 hashes are listed in the results README.

## Tested hardware and software

Every number in the paper was produced on Kaggle with 2 x NVIDIA Tesla T4 (15 GiB each), Python 3.10, FP32:

| Component | PyTorch | CUDA | cuDNN |
|---|---|---|---|
| MuseTalk 1.5 (training, rendering, ablations) | 2.0.1+cu118 | 11.8 | 8.7.0 |
| LatentSync 1.5 (comparator, R13-A) | 2.5.1+cu121 | 12.1 | as shipped with the wheel |
| Scoring (DWPose, SFace/YuNet, SyncNet) | 2.0.1 | CPU only | |

Pinned commits and weights:

- MuseTalk code `c7513c27150a86d8c11222a5058940269fd06196`; Hugging Face `TMElyralab/MuseTalk` revision `c9ac4cdcedcae22c186fbbf67261961e246c4760`; `stabilityai/sd-vae-ft-mse` `31f26fdeee1355a5c34592e401dd41e45d25a493`; `openai/whisper-tiny` `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`; `yzd-v/DWPose` `1a7144101628d69ee7a3768d1ee3a094070dc388`. SHA-256 hashes of every weight file are in `configs/r7_13/model_hashes.json`.
- LatentSync `a229c3948406bc2cf6eaf4873e662e70c6a04746` (stage2.yaml, 20 steps, guidance 1.5, seed 42).
- Wav2Lip `bac9a81e63ecc153202353372e5724b83d9e6322` (wav2lip_gan.pth).
- SadTalker `28b8dfc2ebed9a00238090e5d46329cb77643207` (512 px, no enhancer, pose style 0, expression scale 1, batch 2, seed 42).
- SyncNet (syncnet_python) `907c0b579c2e2d83f0eae1b2ac9e720cde4e5623`, VSHIFT 15.

### NVIDIA L40S (48 GB) and other Ampere or Ada GPUs

These cards were not tested. The steps below are what we expect to work, and results may differ in the last floating-point digits from the T4 runs (we saw training-loss differences up to 8.3e-7 between two Kaggle GPU images).

```bash
conda env create -f environment.yml        # Python 3.10, PyTorch 2.0.1+cu118
conda activate privfedtalk
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
```

PyTorch 2.0.1+cu118 supports Ampere (sm_80, sm_86) and Ada (sm_89) with an NVIDIA driver of version 520 or newer. Keep FP32 and deterministic settings to reproduce the paper:

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=42
```

For LatentSync, create a second environment with `requirements-latentsync.txt`.

## Data

1. HDTF: obtain the video list from the HDTF repository (https://github.com/MRzzm/HDTF) and download the source videos under the dataset's terms. The scripts expect a folder with `source_manifest.csv` and `raw_av/full/<video>.mkv`.
2. Calibration cohort: the paper uses eight speakers, HDTF_CAL_001 to HDTF_CAL_008. The file that maps these pseudonyms to HDTF source videos and time windows (`approved_calibration_cohort.csv`) holds real names and is not in this repository. `configs/r7_13/tasks.json` lists, for each pseudonym, the reference, support and query start times and the SHA-256 of the source file, with video identifiers redacted. The mapping is available on request (see below).
3. Preprocessing is run by the stage runners themselves: 25 fps, 512-pixel letterbox, FFV1 video and 16 kHz PCM audio, 60 s support, two 8 s queries (200 frames) per speaker and one cross-session query for four speakers. The exact ffmpeg commands are logged in each run's `media_preparation.log` in `results.zip`.

## Running the studies

The stage runners were written for Kaggle notebooks. They read inputs below an input root, write a result folder below an output root, use `/kaggle/temp` as scratch, verify SHA-256 checksums of every package and input before running, and keep media and adapters in a separate `*_PRIVATE_MEDIA` archive. On another machine create the scratch folder first (`sudo mkdir -p /kaggle/temp && sudo chown $USER /kaggle/temp`) and pass your own roots.

Each runner needs its protocol files next to it (copy `configs/<study>/*` into the stage folder together with `src/common`), as the checksum manifests in the run folders of `results.zip` record.

```bash
# Local adaptation: adapter training and rendering, seeds 42, 123, 2026 (GPU), then scoring (CPU)
python src/r7_13_musetalk_lora/run.py GEN   /path/to/inputs /path/to/outputs /path/to/hdtf "" 36000
python src/r7_13_musetalk_lora/run.py SCORE /path/to/inputs /path/to/outputs /path/to/hdtf /path/to/R7_13_GEN_PRIVATE_MEDIA.zip 36000

# Generator comparison: LatentSync 1.5 and Wav2Lip renders (GPU), then five-arm scoring (CPU)
python -c "import sys; sys.path.insert(0,'src/comparators'); import run_r8b; run_r8b.main('/path/to/inputs','/path/to/outputs','/path/to/hdtf',('latentsync15','wav2lip'),'/path/to/wav2lip_gan.pth')"
python -c "import sys; sys.path.insert(0,'src/scoring'); import orchestrate_r8b_score as o; o.main('/path/to/inputs','/path/to/outputs','/path/to/hdtf')"

# Ablations: rendering (GPU), then four scoring shards (CPU)
python -c "import sys; sys.path.insert(0,'src/r14_ablation'); import r14_gen; r14_gen.main('/path/to/inputs','/path/to/outputs')"
for s in 1 2 3 4; do
  python -c "import sys; sys.path.insert(0,'src/scoring'); import orchestrate_r14_score as o; o.main('/path/to/inputs','/path/to/outputs',$s)"
done

# LatentSync transfer study: training and merged-weight rendering (GPU), then scoring (CPU)
python -c "import sys; sys.path.insert(0,'src/r13_latentsync_lora'); import r13a_gen; r13a_gen.main('/path/to/inputs','/path/to/outputs',[42])"
python -c "import sys; sys.path.insert(0,'src/scoring'); import orchestrate_r13a_score as o; o.main('/path/to/inputs','/path/to/outputs',42)"
```

### Batch size, precision and multiple GPUs

- Batch: one adjacent frame pair per update on every card. The paper's results depend on this schedule, so we give no larger-batch setting for 24, 48 or 80 GB cards. A 24 GB card has room for the MuseTalk recipe (the T4 runs used 15 GiB cards). LatentSync adapter training reserved 11.4 GiB peak on a T4. MuseTalk training and rendering allocated about 4 GiB each, with 13.8 and 11.9 GiB in the first training run and first render after start.
- Precision: FP32 only. Mixed precision is not implemented and was not tested.
- Multiple GPUs: the runners start one worker process per visible GPU and split the speakers into lanes (for example 001, 003, 005, 007 on GPU 0). There is no data-parallel training. Select GPUs with `CUDA_VISIBLE_DEVICES`.

### Measured time on 2 x T4

| Step | Time |
|---|---|
| MuseTalk adapter training | about 0.55 s per update, about 2.3 min per 256-update adapter |
| MuseTalk rendering, 200 frames | about 69 s |
| R14 ablation generation (22,528 updates, 176 renders) | about 3.8 h |
| LatentSync adapter training | 5.7 to 6.1 s per update, 26 to 28 min per speaker |
| LatentSync 1.5 rendering, 202 frames | 698 to 713 s |
| Wav2Lip rendering, 197 frames | about 53 s |
| SadTalker rendering, 200 frames | about 289 s |

Expect shorter times on an L40S. We have not measured them.

## Reproducing the tables from the released logs (CPU only)

```bash
unzip results/results.zip -d released
pip install numpy pandas scipy
python scripts/reproduce_tables.py --results released/results --out tables_out
```

This rebuilds the tables of local adaptation (`table1_three_seed.csv`), the five generators (`table2_five_arm_means.csv`, `table2_five_arm_contrasts.csv`), the ablations (`table3_ablation.csv`) and the LatentSync transfer contrasts from the per-query metrics, with paired t 95% intervals and exact sign-flip p values. It matches the CSV files in `results/paper_tables/`.

Parameter and FLOP counts (CPU, a few seconds, random weights):

```bash
python scripts/compute_complexity.py --unet-config models/musetalkV15/musetalk.json
python scripts/compute_complexity.py --unet-config models/musetalkV15/musetalk.json --layers 16   # ablation arm
```

## Further studies

| Study | What it tests | How to rerun |
|---|---|---|
| R16 timing calibration (held-out, prospective) | per-speaker audio-video lag estimated on one query and applied to the other | `python analysis/r16_timing_calibration.py --scores <4 R15 SCORE dirs> --qualification r15_sync_qualification.json --out r16out` (protocol: `configs/r16/`) |
| R18 adapter linkability and DP sweep | can a shared adapter be traced to its owner; how much Gaussian noise breaks the link | put the 96 R15 adapter `.pt` files in `~/r18ck`, then `python analysis/r18_linkability_run.py clean` and `python analysis/r18_linkability_run.py <0..15>` (needs `privacy/` on the path; torch not required) |
| Privacy mechanisms | user-level DP with Rényi accounting, analytic Gaussian, pairwise-mask secure aggregation | `python tests/test_privacy.py` (synthetic test fixtures only) |
| R19 five-metric comparison | locked protocol in `configs/r19/`; done, needs GPU renders of the comparators on the held-out cohort | `src/comparators/r19a/` and `notebooks/PrivFedTalk_R19A_GEN_T4x2.ipynb` |
| R26 revised losses and noisy adapters | three training losses and six noise levels on the eight development speakers | code in `analysis/r26/`, protocol and scores in `results/results.zip` under `paper_tables/r26_losses_and_noise` |

`notebooks/PrivFedTalk_R16_R18_CPU_Audit.ipynb` runs R16 and R18 inside a private Kaggle session (built by `notebooks/build_r16_r18_notebook.py`, smoke-tested on synthetic fixtures). The paper's R16 and R18 numbers were produced with the scripts in `analysis/` on the authors' machine, not with this notebook.

All data figures of the paper are regenerated by `python scripts/make_figures.py --results released/results --out figures`.

## Privacy statement

Raw video and audio stay on the client in the training protocol, and only adapter parameters are exchanged in the federated study. `privacy/` implements user-level DP (clipping, Gaussian noise, Rényi and analytic-Gaussian accounting) and pairwise-mask secure aggregation without dropout recovery. They were evaluated analytically and through the R18 audit; no training run used them. The R26 study added noise to finished adapters and rendered the result. R18 shows that an adapter can be matched to another adapter from the same recording, so treat adapters as personal data and keep them on the device.

## Pretrained checkpoints

Adapter checkpoints (.pt) and the cohort mapping file are not published. They are given on request by email to reachme@soumyamazumdar.com. Please include your name and affiliation, the intended use, the study and seed you need (for example R7.13 seed 42, all eight speakers), and confirmation that you will not redistribute the weights or use them to generate video of the speakers outside research evaluation.
