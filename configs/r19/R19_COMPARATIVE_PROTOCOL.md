# PrivFedTalk R19: prospective five-metric comparison against contemporary generators on held-out speakers

Status: LOCKED 2026-12-24 (Asia/Calcutta). No comparator output exists for any held-out (HDTF_CONFIRM) speaker
at the time of locking. Development data (R8, 8 CAL speakers) were seen and motivated the metric choice.

## Arms
A0 PrivFedTalk = MuseTalk 1.5 + client-local LoRA (R15 recipe, seeds 42/123/2026, mean over seeds) + per-speaker
   timing calibration (R16 rule: lag from the other query).
Comparators (single public checkpoint, seed 42 where applicable, pinned commits recorded at run time):
C1 frozen MuseTalk 1.5; C2 LatentSync 1.5 (stage2, 20 steps, guidance 1.5); C3 Wav2Lip (GAN); C4 SadTalker
(full 512, no enhancer); C5 KeySync (official release); C6 LatentSync 1.6 if its weights are reachable.
Image-animation models (Hallo, EchoMimic) are run as a secondary block (they animate a single photo and do not
preserve the source video, so geometry/PSNR against the real video are not like-for-like); not in the 4-of-5 count.
Every comparator also receives the same timing calibration (lag from the other query), so the sync comparison is
calibrated-versus-calibrated. Uncalibrated values are reported too.

## Cohort
The 28 R15 held-out speakers whose real-video controls qualified for both queries (sync metrics) and all 32 for the
other metrics; queries query1 and query2; common frame window = minimum frame count across arms, applied to all.

## Five primary metrics (fixed now) and practical margins delta
M1 mouth PSNR (dB), higher better, delta = 0.20
M2 calibrated SyncNet margin m_khat, higher better, delta = 0.30
M3 NMLE, lower better, delta = 0.0010
M4 SFace identity similarity, higher better, delta = 0.005
M5 temporal jitter error, lower better, delta = 0.0002

## Decision per comparator and metric
Speaker-level paired difference d (PrivFedTalk minus comparator, sign-aligned so positive = PrivFedTalk better).
Two-sided paired t 95% CI; sign-flip p (200,000 draws, seed 19019, plus-one); Holm correction over the 5 metrics
within each comparator.
Superior: Holm-adjusted p < 0.05 and mean d > delta.  Equivalent: whole 95% CI inside (-delta, +delta).
Inferior: Holm-adjusted p < 0.05 and mean d < -delta.  Otherwise: inconclusive.
Target (research goal, reported whether met or not): Superior on >= 4 of 5 metrics against each of C2, C5, C6.

## Additional (descriptive) dimensions
LSE-C, LSE-D, face PSNR/SSIM, mouth SSIM, render time per 200 frames, peak GPU memory, trainable parameters,
bytes leaving the device.

## Not allowed after outcomes
No change of metrics, deltas, comparators, windows, speakers or statistics. A failed target is reported as failed.
