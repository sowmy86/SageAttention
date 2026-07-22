"""Benchmark for SageAttention issue #378 (RTX 5080, sm_120, 84 SMs).

Shape taken from the issue: B=1, H=40, S=32760, D=128, causal=False, bf16.
Compares BF16 SDPA, SageAttention2 (FP8), SageAttention3 (FP4) end-to-end,
and the SA3-FP4 attention kernel alone (quantization excluded).
"""
import torch
import torch.nn.functional as F

from sageattention import sageattn
from sageattn3 import sageattn3_blackwell
from sageattn3.api import (
    preprocess_qkv,
    scale_and_quant_fp4,
    scale_and_quant_fp4_permute,
    scale_and_quant_fp4_transpose,
    blockscaled_fp4_attn,
)

B, H, S, D = 1, 40, 32760, 128
IS_CAUSAL = False

torch.manual_seed(0)
q = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)
v = torch.randn(B, H, S, D, device="cuda", dtype=torch.bfloat16)

props = torch.cuda.get_device_properties(0)
print(f"GPU: {props.name}, CC {props.major}.{props.minor}, SMs: {props.multi_processor_count}")

flops = 4 * B * H * S * S * D  # non-causal


def bench(fn, warmup=5, iters=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    ms = start.elapsed_time(end) / iters
    return ms, flops / (ms * 1e-3) / 1e12


def sim(a, b):
    a = a.flatten().to(torch.float32)
    b = b.flatten().to(torch.float32)
    return F.cosine_similarity(a, b, dim=0).item()


# Reference + accuracy
o_ref = F.scaled_dot_product_attention(q, k, v, is_causal=IS_CAUSAL)
o_sa3 = sageattn3_blackwell(q, k, v, is_causal=IS_CAUSAL)
print(f"SA3-FP4 vs BF16 SDPA cosine sim: {sim(o_sa3, o_ref):.5f}")

# Preprocess once for kernel-only timing (quantization excluded, as in the issue)
qp, kp, vp, delta_s = preprocess_qkv(q, k, v, True)
qlist = scale_and_quant_fp4(qp)
klist = scale_and_quant_fp4_permute(kp)
vlist = scale_and_quant_fp4_transpose(vp)
KL = k.size(2)

rows = []
rows.append(("BF16 SDPA", *bench(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=IS_CAUSAL))))
rows.append(("SA2-FP8", *bench(lambda: sageattn(q, k, v, is_causal=IS_CAUSAL))))
rows.append(("SA3-FP4 (end-to-end)", *bench(lambda: sageattn3_blackwell(q, k, v, is_causal=IS_CAUSAL))))
rows.append(("SA3-FP4 (kernel only)", *bench(lambda: blockscaled_fp4_attn(qlist, klist, vlist, delta_s, KL, IS_CAUSAL, True, True))))

print(f"\n{'Backend':<24}{'ms':>10}{'TFLOPS':>10}{'vs SDPA':>10}{'vs SA2':>10}")
sdpa_t = rows[0][2]
sa2_t = rows[1][2]
for name, ms, tf in rows:
    print(f"{name:<24}{ms:>10.3f}{tf:>10.1f}{tf / sdpa_t:>10.2f}x{tf / sa2_t:>10.2f}x")
