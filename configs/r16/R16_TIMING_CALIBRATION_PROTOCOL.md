# PrivFedTalk R16: per-speaker audio-visual timing calibration, prospective test on the R15 held-out cohort

Status: LOCKED before any R15 SyncNet offset curve was opened. Written 2026-12-24 (Asia/Calcutta).
The author of this lock has seen only the R15 aggregate sync-margin row in PrivFedTalk_R15_Analysis.md
(frozen 4.257850, LoRA 4.309797, 28 qualified speakers). No R15 per-track SyncNet distance array,
offset, or per-speaker sync value has been viewed.

## Development finding that motivates the test (R8-B, 8 calibration speakers, already observed)

SyncNet offset curves (31 offsets, interior window) show that MuseTalk 1.5 output, frozen or with the
LoRA adapter, is aligned to the audio at a non-zero, speaker-consistent lag (between -2 and +3 frames),
while real video and LatentSync 1.5 are aligned at 0. Estimating the lag on one 8 s query and evaluating
the fixed-lag margin on the other query of the same speaker raised the MuseTalk margin from 3.02 to 8.28
(frozen) and from 3.07 to 8.32 (LoRA), 8/8 speakers. These numbers are development results and are not
evidence for the held-out test.

## Hypothesis

H1. For speakers of the R15 held-out cohort, a timing lag estimated from one query of a speaker and
applied to the other query increases the SyncNet fixed-lag margin of the LoRA-personalized model.

## Data

R15 scoring outputs (four shards, numeric archives only): SyncNet per-track distance arrays
`sync/<speaker>_<query>_<arm>_aligned_distances.npz` (field `interior_curve`, 31 offsets, -15..+15).
Arms: frozen, LoRA seeds 42, 123, 2026. Queries: query1, query2.
Inclusion: the R15 sync qualification rule unchanged (both real-control queries qualified; 28 of 32
speakers per the R15 record). If the arrays are missing for an included track, that speaker is excluded
from R16 and the exclusion is reported; no other exclusion.

## Definitions

margin_k(c) = (c[k-8] + c[k+8]) / 2 - c[k], with c indexed by offset in frames. margin_0 equals the
R8/R15 fixed-lag margin.
Lag estimate from a curve c: k_hat = argmax over k in {-6,...,+6} of margin_k(c); ties go to the k
with the smallest |k|, then the smaller k.
For one speaker and one arm/seed: calibrated value = mean over the two directions
(query1 -> query2, query2 -> query1) of margin_{k_hat(estimation query)}(evaluation query curve);
uncalibrated value = mean of margin_0 over query1 and query2.
LoRA speaker value = mean over seeds 42, 123, 2026 of the per-seed values.

## Primary analysis

Speaker-level difference d = calibrated - uncalibrated for the LoRA arm. Report the mean, two-sided
Student t 95% CI, number of speakers with d > 0, and a two-sided sign-flip p value with 200,000
Monte Carlo draws, random seed 16016, plus-one correction.
Decision rule (fixed now): H1 is supported if the lower 95% CI bound of mean d exceeds 1.0 margin unit.
Otherwise the result is reported as not supported. Either outcome is reported.

## Secondary analyses (descriptive, no multiplicity correction)

S1 the same analysis for the frozen arm; S2 calibrated LoRA minus calibrated frozen;
S3 lag stability: fraction of speakers whose k_hat is equal for query1 and query2 (per arm/seed);
S4 agreement of k_hat between frozen and each LoRA seed; S5 calibrated value minus per-query oracle
(max over k in -6..+6 of margin_k on the evaluation query itself); S6 the distribution of k_hat.

## Not claimed by this test

No visual-quality, identity or geometry change is claimed (calibration is a pure audio/video time
shift). Comparison with other generators on R15 is not possible because R15 has no comparator arms.
An independent, non-SyncNet check (cross-correlation of generated and real lip aperture over lags)
requires the private media and is specified in R16_LIP_APERTURE_CHECK in the companion notebook.
