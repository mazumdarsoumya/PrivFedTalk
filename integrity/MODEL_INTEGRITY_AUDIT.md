# Model and evaluation integrity audit

Run on 24 December 2026 on a Kaggle CPU (886.9 s, no GPU). The rules were written before the run (INTEGRITY_AUDIT_PLAN.md, SHA-256 403e2bd1b6a010d580b41b7223fe3db2f3672e28e9100b8e456ef36b4f68cd6a). Full output: results/integrity/integrity_result.json.

| Check | Result | Outcome |
|---|---|---|
| Model identity | MuseTalk commit c7513c27150a86d8c11222a5058940269fd06196. unet.pth SHA-256 7ebf6c98c181e20838e4c0054e96e944ac60d5d692cc01db42839fe11b787007, equal to the value the training runs enforced before loading. VAE and Whisper files also equal | pass |
| Checkpoint loading | 686 tensors, 0 missing keys, 0 unexpected keys. 686 of 686 tensors equal the file after loading, 0 of 686 before | pass |
| Frozen backbone | Digest over 849,947,844 parameters identical before and after three adapter updates. 0 backbone tensors received a gradient | pass |
| Adapter training | At update 1 every B has a gradient (smallest norm 1.1e-5) and A has none, as expected for B = 0. After three updates all A and B changed | pass |
| Archived adapters | 96 of 96: 10 layers, 64,000 finite values, 256 updates, no empty layer (smallest B norm 0.319), trained A closest to the initial A of its own seed | pass |
| Merging | Largest difference between merged and separate adapter 2.3e-5, on outputs up to 8.5 (limit 1e-4) | pass |
| Functional sensitivity | Zero adapter: bit-identical output. Trained adapter: largest change 0.868. The same adapter on a randomly initialized backbone: 0.0043 | pass |
| Regeneration of archived renders | Speakers 001, 011, 021, 031, frames 50, 100, 150, four arms: 48 of 48 crops closest to their own archived render. Mean absolute difference 0.013 on average, 0.027 at most (limit 1.0 of 255 grey levels). Nearest wrong arm: 0.075 or more. Adapted render against a replay without the adapter: 3.67. Against another speaker's adapter: 3.25 | pass |
| Metric implementation | 17 of 17 tests with known answers (tests/test_metrics.py) | pass |
| Statistical reproducibility | 74 of 74 checks of manuscript numbers against the released records (scripts/verify_manuscript_numbers.py) | pass |

## What the audit does not show

- It was built with the same workflow as the study. A co-author should repeat it.
- The training test uses three updates. The 96 original training runs were not repeated. They checked the backbone with PyTorch version counters after each adapter was removed and did not store a digest.
- Four of 32 speakers were regenerated, in the central mouth area only. The video scoring was not repeated.
- For the held-out study (Table II) the package holds per-speaker values of NMLE and mouth PSNR only. The other seven rows of the table cannot be recomputed from the package, because the per-query archives are still private.
- The "64 local only" row of the federated table comes from another run and is not in the automatic check.

## How a co-author repeats it

1. Without private data: `python integrity/integrity_audit.py --models MODELS --musetalk MUSETALK --package configs/r7_13_flat --out OUT`, where the package folder holds adapter_plan.json, model_hashes.json and r723_extension.py. This covers every check except the archived adapters and the regeneration.
2. With the private Kaggle datasets: open integrity/PrivFedTalk_Integrity_Audit_CPU.ipynb on Kaggle, attach HDTF, the R15 cohort file and the R15 media archives, set the accelerator to None and run all cells. It takes about 15 minutes.
3. `python tests/test_metrics.py` and `python scripts/verify_manuscript_numbers.py RESULTS main.tex supplement.tex`.
