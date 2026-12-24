# Model and evaluation integrity audit: plan
Written 2026-12-24 before any result of the audit was seen. CPU only. No score of the paper is recomputed or changed by it.

Speakers for the replay: held-out 001, 011, 021 and 031. Query 1, frames 50, 100 and 150. Arms frozen and adapter seeds 42, 123 and 2026. No replacement.

Checks and pass rules
1. Weights: SHA-256 of `musetalkV15/unet.pth` and `musetalk.json` equals the value recorded by the training runs.
2. Loading: the pinned MuseTalk class loads the checkpoint with zero missing and zero unexpected keys, and every tensor in the model afterwards equals the tensor in the file. The same model without loading must differ from the file.
3. Frozen backbone: a digest over all backbone tensors is equal before and after a short training run with the archived adapter code (3 updates on speaker 001, target = its own enrollment frame, a procedural test and not a repeat of the paper's training). No backbone tensor receives a gradient.
4. Adapter training: at update 1 every B matrix has a nonzero gradient and A has a zero gradient, because B starts at zero. After the updates every A and B has changed.
5. Archived adapters: all 96 have 10 layers, 64,000 values, finite entries and a nonzero B in every layer. The recorded initial A of the adapter's own seed is closer to its trained A than that of the other two seeds.
6. Merging: adding BA/r to the weights and running the adapter branch give the same prediction (maximum absolute difference at most 1e-4 in latent units).
7. Functional sensitivity: a zero adapter leaves the output bit-identical. A trained adapter changes it. The same trained adapter on a randomly initialized backbone is tested as a repeat of the earlier fault.
8. Replay: frames regenerated here from the public weights and the archived adapter are compared with the archived held-out renders in the central mouth area of the face box (x 32 to 68 percent, y 62 to 88 percent), where the blending mask is fully open. For every speaker and frame, the archived clip of an arm must be closest to the replay of the same arm among the four arms and another speaker's adapter. The mean absolute difference of matched pairs is reported in grey levels (0 to 255), with 1.0 as the pass limit. Training and rendering ran on a T4 GPU and the replay runs on a CPU with newer library versions, so exact equality is not expected.
A failed check is reported as failed.
