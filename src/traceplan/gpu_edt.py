"""Exact three-dimensional min-plus EDT for the opt-in CUDA planner."""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N", "INNER"], do_not_specialize_on_alignment=["N", "INNER"])
def _lines(src, dest, N, INNER, TILE: tl.constexpr, SPAN: tl.constexpr):
    line = tl.program_id(0)
    i = tl.program_id(1) * TILE + tl.arange(0, TILE)
    j = tl.arange(0, SPAN)
    base = (line // INNER) * INNER * N + line % INNER
    f = tl.load(src + base + j * INNER, mask=j < N, other=float("inf"))
    delta = (i[:, None] - j[None, :]).to(tl.float32)
    result = tl.min(f[None, :] + delta * delta, 1)
    tl.store(dest + base + i * INNER, result, mask=i < N)


def edt_tensor(mask, res=1., empty=False):
    """SciPy rounds only after sqrt and metric scaling. Its all-empty sentinel is (-1,0,0)."""
    if empty:
        axes = [torch.arange(n, device=mask.device, dtype=torch.float64) for n in mask.shape]
        d2 = (axes[0][:, None, None] + 1).square() + axes[1][None, :, None].square() + axes[2].square()
    else:
        d2 = torch.where(mask, 0., float("inf")).contiguous()
        out = torch.empty_like(d2)
        inner = 1
        for n in reversed(mask.shape):
            _lines[(mask.numel() // n, triton.cdiv(n, 16))](
                d2, out, n, inner, 16, triton.next_power_of_2(n), num_warps=4)
            d2, out = out, d2
            inner *= n
    return (d2.double().sqrt() * res).float()
