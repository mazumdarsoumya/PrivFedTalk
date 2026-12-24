# R13-A GEN: R7.13 adapter on LatentSync 1.5 (calibration)

Each run takes the seeds it is given, from 42, 123 and 2026. For each seed it trains the unchanged R7.13 adapter on each of the 8 calibration speakers' 60 s support: rank 4, the same ten audio cross-attention projections, 64,000 parameters, 256 FP32 updates, LatentSync's own denoising loss, no sync or perceptual loss. It then renders all 20 queries with R8-B's exact inference settings. Two T4 lanes run 4 speakers each.

Amendment 2 (before any adapted render). In R13-A-Q a zero adapter in wrapper form changed 17 of 202 frames. The wrapper's added exact zero is not bit-neutral on GPU. Inference therefore merges the adapter into the weights, using where(delta==0, W, W + B@A/r), and runs the base graph. Every run first requires that a zero merge leaves the U-Net bit-identical. The base render reproduced R8-B bit for bit in R13-A-Q, so the archived R8-B LatentSync renders are the frozen comparator.

Media checks: reference and audio bytes, extraction commands, and the decoded support frames recorded in R13-A-Q. No scoring here; the R8-B evaluator scores later on CPU. Exploratory calibration on reused speakers, not confirmatory. PRIVATE_MEDIA.bin holds renders and adapters and stays private.
