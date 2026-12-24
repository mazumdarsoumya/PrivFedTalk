# PrivFedTalk R20-A: face-detector amendment to R20

Status: LOCKED 2026-12-24 03:10 (Asia/Calcutta), after the locked R20 run and before any re-run.

What happened in the locked R20 run (Kaggle CPU, script SHA-256 prefix 9c547609, r20_series.json SHA-256
754c8e269888af9eb36129645a7f4248f09ef2577a83705352aadaed3e7bba33). The Haar cascade found no face in
15% of real frames and 19-20% of generated frames. For 6 of the 28 primary speakers (006, 007, 017, 027, 031,
032) no track reached the 50-frame minimum, so the per-speaker mean is undefined and the locked primary
statistic is NaN. The locked script printed "H20 not supported" only because NaN > 0.02 evaluates false.
The locked primary is therefore not evaluable as written. This is recorded as an instrument failure.

What was seen before this amendment. The complete-case version of the locked statistic on the 22 speakers
with data (mean of r(Lhat) - r(0) = 0.155, 95% CI 0.101 to 0.209, 19 of 22 positive). The amendment is
therefore NOT blind to outcome and its result is labelled post hoc.

Change. Only the face box. On frames where the Haar cascade (unchanged parameters) finds no face, the
OpenCV YuNet detector (face_detection_yunet_2023mar.onnx, SHA-256
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4; score threshold 0.6, NMS 0.3) is
run and its largest face is turned into a square of side w centred on the YuNet box. If both fail, the
previous box is kept as before. LBF model, aperture formula, clip cutting, lag rule, statistic, 50-frame
minimum, sign-flip seed and the 0.02 threshold are unchanged. Frames where YuNet supplied the box are counted
per query (yunet_frames).

Reporting. Both results are reported: (1) the locked run as not evaluable, with the complete-case figure
marked as a deviation; (2) the R20-A run, marked post hoc. If R20-A still leaves a speaker without any
valid track, that speaker is reported as missing and the statistic is computed on the rest.
