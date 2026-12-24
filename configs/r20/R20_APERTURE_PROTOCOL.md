# PrivFedTalk R20: independent (non-SyncNet) test of the timing correction

Status: LOCKED 2026-12-24 (Asia/Calcutta) before any lip-aperture series of an R15 speaker exists.

Question. Does shifting the personalized output by the SyncNet-estimated lag make its mouth movement follow
the real recording more closely, judged without SyncNet?

Measurement. Inner-lip aperture per frame (OpenCV LBF 68 points: mean of gaps 61-67, 62-66, 63-65, divided by
the 36-45 eye distance) for the real query clip (cut exactly as the R15 scorer: 25 fps, frames
[start, start+200), 512 letterbox) and for the frozen and LoRA (seeds 42, 123, 2026) renders.
Code: analysis/r20_aperture.py (series), analysis/r20_stats.py (statistics).

Lag rule. Lhat = k_real - k_gen, both SyncNet best offsets (R16 rule, range -6..6) measured on the OTHER
query of the same speaker. Convention derived from syncnet_python calc_pdist (video frame i vs audio frame i+k).
r(L) = Pearson correlation of real[t] and generated[t+L] over frames where both apertures exist (>= 50 frames).

Primary. 28 speakers whose real controls qualified for both queries (R15 rule). Per speaker: mean over the two
queries and three seeds of r(Lhat) - r(0). Paired t 95% CI; sign-flip p (200,000 draws, seed 20020, plus-one).
H20 supported if the lower 95% bound exceeds 0.02.

Secondary (descriptive). Same for the frozen arm; fraction of tracks whose aperture best lag (argmax over -6..6)
is within 1 frame of the same-query SyncNet prediction k_real - k_gen; audio-RMS-to-aperture correlation at lag 0
for generated and real clips.

Qualitative pack (fixed now). Speakers HDTF_CONFIRM_006 (largest lag, -3), 010 (largest NMLE gain), 020
(median NMLE change), 026 (NMLE worse after adaptation); query1; frames 40-63; real, frozen, lora42.
