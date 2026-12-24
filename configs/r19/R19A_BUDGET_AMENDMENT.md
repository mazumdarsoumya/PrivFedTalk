# PrivFedTalk R19-A: budget and comparator amendment to R19

Status: LOCKED 2026-12-24 (Asia/Calcutta) before any comparator output exists for a held-out (HDTF_CONFIRM) speaker.
Parent: R19_COMPARATIVE_PROTOCOL.md, SHA-256 d390cd99861955632978d2c246f70ceb91eae2577f7b7c30b3f29de182b9279b.
Reason: 5 h 23 min of T4 x2 quota remain. The parent design (two queries, 28 speakers) needs several times that.

## Comparators (six, all public checkpoints with released inference code, default sampler settings)
C1 MuseTalk 1.5, frozen (renders exist from R15). C2 LatentSync 1.5 (commit a229c39, 20 steps, guidance 1.5, no DeepCache).
C3 Wav2Lip GAN (commit bac9a81). C4 SadTalker 512 full (commit 28b8dfc). C5 KeySync (commit 5e2503b, 10 steps).
C7 VideoReTalking (commit d32e8e5), ADDED here so that at least five comparators remain if C5 cannot run on a T4.
C6 LatentSync 1.6 is dropped: its released 512-pixel configuration needs more memory than a T4 has.
No comparator was added or dropped because of its expected quality. PrivFedTalk is the unchanged R15 adapter
(seeds 42, 123, 2026, mean over seeds, renders exist). It is not retuned for this comparison.

## Inputs
Same enrollment frame (ref.png) and same aligned query audio, byte-verified against the R15 media manifests.
Video-to-video models get 200 copies of ref.png at 25 fps. No model sees a real query frame.

## Cohort and stopping
query1 only. Speakers in fixed cohort order over the 28 with qualified real controls: 002, 004-008, 010, 011, 013-032.
Rendering proceeds speaker by speaker in that order and stops on the clock, never on a result. No clip starts that is not
expected to finish by the deadline. Each comparator is analysed on every speaker for which it has a technically
valid render. A comparator with fewer than 8 speakers is descriptive only. Failed clips are reported as missing.
KeySync runs alone on GPU 1 for the first 14 speakers, after which GPU 1 takes speakers from the common queue. If its first clip fails or takes over 1500 s, KeySync is stopped and reported as not
feasible on a T4, and GPU 1 takes speakers from the common queue.
KeySync memory adaptation: the keyframe and interpolation networks are moved between CPU and GPU so that one is
resident at a time. Weights, precision, sampler, seed and batch composition are unchanged.

## Endpoints
The five metrics, margins (0.20 dB, 0.30, 0.0010, 0.005, 0.0002), paired t interval, sign-flip p (seed 19019), Holm
correction and the four verdicts of the parent are unchanged. Only M2 changes: with one query the lag cannot come from the
other query, so every arm, PrivFedTalk included, gets its own best lag in -6..6 on the same clip.
Common frame window: minimum frame count over all arms.

## Claim rule
Target unchanged: superior on at least 4 of 5 metrics. The count is reported for every comparator, met or not.
Mean rank is descriptive. Outputs are not inspected for quality before scoring.
