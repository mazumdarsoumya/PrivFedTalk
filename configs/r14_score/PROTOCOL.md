# R14-SCORE: scoring shards for the MuseTalk ablations

There are four CPU shards:
1. ref, u64, u1024
2. r1, r16, l1
3. l16, s15, s30
4. tdc05, xspk

Each shard uses the unchanged R8-B evaluator on the 16 primary queries.

Amendment 1, written before any score: the ref arm reproduced R7.13 training step for step, but its renders differ in the last float32 bits. The bit-exact render replay is therefore replaced by a metric replay with fixed tolerances (see protocol.json). Ablation contrasts are computed against the ref arm from this evaluator and against frozen MuseTalk from R8-B.

These are descriptive development-set results. They do not change R12.
