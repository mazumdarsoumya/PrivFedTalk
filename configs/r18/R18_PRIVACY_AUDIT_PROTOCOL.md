# PrivFedTalk R18: adapter linkability and differential-privacy audit on the R15 adapters

Status: LOCKED 2026-12-24 (Asia/Calcutta) before any R15 adapter was loaded for this purpose.
Classification: exploratory privacy audit (no efficacy claim).

Question. If a personalized adapter leaves the client (as in any federated or shared deployment),
can an observer link it to the person it was trained on? How much Gaussian noise (user-level DP,
clipped to C) is needed before linkage falls to chance?

Data. The 96 R15 adapters (32 held-out speakers x seeds 42, 123, 2026), read inside the private
Kaggle session. Only aggregate statistics are written out.

Representation. Effective update B_l A_l / r concatenated over the 10 adapted layers
(privacy/linkability.py, effective_vector). Speakers lacking any of the three seeds are excluded
and counted.

Attack. Gallery = one seed, probe = another seed; match each probe to the gallery speaker with
the highest cosine similarity; average over the 6 ordered seed pairs. Report top-1 accuracy
(chance 1/32), ROC AUC of same-speaker versus different-speaker similarity, and mean similarities.

Noise sweep. C = median adapter norm over the 96 adapters (fixed rule). For eps in
{0.5, 1, 2, 4, 8, 16, 32, 64, 128}, delta = 1e-5: sigma from the exact analytic Gaussian mechanism
(one release); every gallery and probe adapter is clipped to C and receives independent
N(0, (sigma C)^2) noise; noise RNG seed 18018. Additional sigma values {0, 0.001, 0.003, 0.01,
0.03, 0.1, 0.3} (no formal guarantee) locate where linkage breaks.

Reported as. Clean top-1 and AUC; the curve of top-1/AUC against eps and sigma. Utility of noisy
adapters is not measured here (requires GPU rendering, R17).
