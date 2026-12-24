# PrivFedTalk R19-A scoring note
Status: LOCKED 2026-12-24 (Asia/Calcutta) after generation finished and before any comparator clip was scored or viewed.
Parent: R19A_BUDGET_AMENDMENT.md, SHA-256 bd92ce9e1ced9bafa8eb6622dda1400129124905e4abddbf1a38c073bf12affe. Nothing in the parent changes.
Known at the time of writing: render counts and native frame counts only (Wav2Lip 26 clips of 197 frames, VideoReTalking 23 of 197,
SadTalker 23 of 200, LatentSync 1.5 21 of 202, KeySync 1 of 196).

1. Arms: frozen MuseTalk, PrivFedTalk seeds 42/123/2026, LatentSync 1.5, Wav2Lip, SadTalker, VideoReTalking. KeySync was stopped by the
   1500 s rule after one clip (1530 s), so it is not an arm: not scored, reported as not feasible on a T4.
2. Window: 197 frames, the minimum over the arms. The first 197 decoded frames of every clip and 197*640 audio samples are used.
3. Metrics use the R15 scorer (package f993242b...) with only counted text substitutions 200 to 197 and 195 to 192, and an arm list per speaker.
   M1 mouth_psnr_db. M3 nmle. M4 sface_query, the SFace similarity to the real query used in the development table, on frames 8,18,...,188 valid in all
   arms of that speaker (at least 18). M5 temporal_jitter_error. A metric is missing for a clip if any of the 197 frames fails (parent scorer rule).
4. M2: m_k = (mean d[k-8] + mean d[k+8])/2 - mean d[k] on the aligned SyncNet distance rows 15:-15, k in -6..6. The clip's value is max over k.
   m_0 is reported as the uncalibrated value. Exactly one full-length face track is required, otherwise missing.
5. PrivFedTalk is the mean of three seeds per speaker; if a seed is missing the speaker is missing for that metric.
6. For each comparator and metric, all speakers with both values are used. Fewer than 8 speakers: descriptive, no verdict.
   d is sign-aligned so positive favours PrivFedTalk. t interval, sign-flip (200000 draws, seed 19019, plus one), Holm over the five metrics.
7. Regression check: per-frame NMLE and mouth MSE of the four MuseTalk arms must match the archived R15 values on frames 0 to 196 (tolerance 1e-4).
   If they do not match, no verdict is reported until the cause is found.
8. Scoring is split into five CPU shards by speaker. Shards do not change any computation.
