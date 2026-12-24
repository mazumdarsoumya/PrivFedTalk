# R14: one-factor ablations of the PrivFedTalk recipe (MuseTalk 1.5)

The R7.13 recipe (rank 4, last 10 audio cross-attention projections, 256 updates, 60 s support, seed 42) is the reference. Each arm changes one factor:
- Updates: 64 and 1024 (snapshots of one run, so 256 is the reference).
- Rank: 1 and 16.
- Placement: the last projection only, and all 16 projections.
- Support length: 15 s and 30 s.
- Loss: the historical temporal-difference consistency term at weight 0.5.

A specificity control (xspk) renders each speaker with another speaker's adapter. It tests whether the gain is personal or just a generic correction of the backbone.

The reference arm must decode frame-identically to the archived R7.13 seed 42 renders. That replays the whole training and rendering chain.

All arms are scored later with the unchanged R8-B evaluator on the primary queries. These are descriptive development-set results. The R12 recipe does not change whatever they show. No media or adapters leave PRIVATE_MEDIA.bin.
