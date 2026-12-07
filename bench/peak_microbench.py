"""Measured peaks of the visible GPU (a MIG slice has no published spec).

Reports device-memory bandwidth (large copy) and dense matmul throughput in
bf16 and FP8 (torch._scaled_mm, e4m3), the denominators for per-kernel
roofline percentages.

Usage: python bench/peak_microbench.py
"""
import torch


def timed(fn, iters=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1e3  # seconds


def main():
    dev = torch.cuda.get_device_properties(0)
    print(f"{dev.name}, {dev.multi_processor_count} SMs, {dev.total_memory / 2**30:.1f} GiB")
    n = 1 << 28  # 512 MiB of bf16 per buffer
    a, b = torch.empty(n, dtype=torch.bfloat16, device="cuda"), torch.empty(n, dtype=torch.bfloat16, device="cuda")
    t = timed(lambda: b.copy_(a))
    print(f"copy bandwidth: {2 * a.numel() * 2 / t / 1e9:.0f} GB/s (read + write)")
    m = 8192
    x = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    t = timed(lambda: x @ y)
    print(f"bf16 matmul {m}^3: {2 * m**3 / t / 1e12:.0f} TFLOPS")
    try:
        xf = x.to(torch.float8_e4m3fn)
        yf = y.to(torch.float8_e4m3fn).t().contiguous().t()  # column-major second operand
        one = torch.tensor(1.0, device="cuda")
        t = timed(lambda: torch._scaled_mm(xf, yf, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
        print(f"fp8 matmul {m}^3: {2 * m**3 / t / 1e12:.0f} TFLOPS")
    except Exception as err:  # no FP8 tensor cores or unsupported build
        print(f"fp8 matmul: unavailable ({type(err).__name__}: {err})")


if __name__ == "__main__":
    main()
