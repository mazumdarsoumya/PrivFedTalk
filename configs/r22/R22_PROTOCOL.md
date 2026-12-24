# PrivFedTalk R22: phoneme-viseme check, combined pipeline, fixed qualitative frames

Status: LOCKED 2026-12-24 (Asia/Calcutta) before any phoneme label, phoneme-aligned aperture value or time-shifted
reconstruction score of a held-out speaker exists. The R15, R16 and R20-A outcomes are known, including the overall
aperture series, so part A is a new test on seen speakers and not a fully independent confirmation.
CPU only. 28 speakers with qualified real controls, query1 and query2, arms frozen and LoRA (seeds 42, 123, 2026).

## Common
Landmarks: OpenCV LBF 68 points, Haar face box with YuNet fallback (as R20-A). Lags k: SyncNet best offsets (R16 rule)
measured on the OTHER query of the same speaker. Speaker value: mean over queries and seeds. Paired t 95% CI, sign-flip
p (200,000 draws, seed 22022, plus-one).

## A. Phoneme-viseme agreement
Phonemes: facebook/wav2vec2-lv-60-espeak-cv-ft on the 8 s query audio, greedy CTC, one event at the centre of each run.
Bilabial events: labels p, b, m and their length or aspiration variants. The lips must close for these sounds.
Audio frame a = floor(25 t). A clip with offset k shows audio frame a at video frame a - k.
Closure score of an event: 1 minus the percentile rank (within the clip) of the smallest inner-lip aperture in the
window of +-2 frames around the expected video frame. Chance: the same score averaged over all frame positions.
V = mean event score - chance. V = 0 means no relation between bilabials and lip closure.
Validity gate: the real recordings at their own calibrated lag must have V with a 95% CI above 0, else part A is
reported as invalid. Clips with fewer than 3 bilabial events are skipped.
Primary A: V(LoRA, calibrated) - V(LoRA, uncalibrated). Supported if the lower 95% bound exceeds 0.
Secondary A (descriptive): the same for the frozen arm; LoRA minus frozen, both calibrated; real calibrated value;
the analogous opening score for open vowels (labels starting with a, ae or open back a), using the largest aperture.

## B. Combined pipeline, 2 x 2 (descriptive)
Personalization no/yes x calibration no/yes. Video-to-video shift L = k_real - k_gen. Real frame t is warped to the
reference pose by a similarity transform on seven upper-face points and compared with generated frame t (uncalibrated)
or t + L (calibrated). Both use the same frames t = 6..193. Mouth PSNR in the box of the warped real mouth landmarks (pad max(8 px, 20%)), NMLE from
the 20 mouth points over eye distance. LBF landmarks replace DWPose, so values are not comparable with the R15 table.

## C. Qualitative frames
Speakers 006, 010, 020, 026 (fixed in R20), query1. Frames chosen on the real clip only, within 40..63: smallest
aperture, largest aperture. Shown: real, frozen, LoRA seed 42, LoRA seed 42 calibrated. No frame is replaced.
