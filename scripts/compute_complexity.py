"""Count MuseTalk 1.5 U-Net parameters and forward FLOPs per frame, and the adapter overhead.

Usage:
    python scripts/compute_complexity.py --unet-config models/musetalkV15/musetalk.json

Runs on CPU with random weights (only shapes matter). Needs torch>=2.1 and diffusers.
"""
import argparse, json
import torch
from diffusers import UNet2DConditionModel
from torch.utils.flop_counter import FlopCounterMode

ap = argparse.ArgumentParser()
ap.add_argument('--unet-config', required=True)
ap.add_argument('--rank', type=int, default=4)
ap.add_argument('--layers', type=int, default=10)
a = ap.parse_args()

unet = UNet2DConditionModel.from_config(json.load(open(a.unet_config))).eval()
print('unet_parameters', sum(p.numel() for p in unet.parameters()))
x = torch.zeros(1, 8, 32, 32)
audio = torch.zeros(1, 50, 384)
with torch.no_grad(), FlopCounterMode(display=False) as fc:
    unet(x, torch.zeros(1, dtype=torch.long), encoder_hidden_states=audio)
print('unet_flops_per_frame', fc.get_total_flops())

# Adapter: the last `layers` audio cross-attention output projections.
names = [n for n, _ in unet.named_modules() if n.endswith('attn2.to_out.0')]
tokens = {}
hooks = [unet.get_submodule(n).register_forward_hook(
    lambda m, i, o, n=n: tokens.__setitem__(n, i[0].shape[1])) for n in names]
with torch.no_grad():
    unet(x, torch.zeros(1, dtype=torch.long), encoder_hidden_states=audio)
for h in hooks:
    h.remove()
sel = names[-a.layers:]
params = flops = 0
for n in sel:
    m = unet.get_submodule(n)
    params += a.rank * (m.in_features + m.out_features)
    flops += 2 * a.rank * (m.in_features + m.out_features) * tokens[n]
print('cross_attention_projections', len(names))
print('adapter_parameters', params, 'payload_bytes_fp32', 4 * params)
print('adapter_flops_per_frame_unmerged', flops, 'merged', 0)
