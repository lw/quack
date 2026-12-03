# Copyright (c) 2026, QuACK team.
# PDL ordering of the SM100 GEMM: a predecessor kernel releases its dependents at once
# (griddepcontrol.launch_dependents) and writes the GEMM's A or B only after a long delay.
# The GEMM starts early, so it must order every operand load after griddepcontrol.wait:
# its output must be bitwise equal to the same GEMM on the source data. The load warp
# decodes its first tile before that wait; this checks that no load moved with it.

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from quack.compile_utils import make_fake_stream, make_fake_tensor
from quack.cute_dsl_utils import get_device_capacity
from quack.gemm_config import GemmConfig
from quack.gemm_interface import gemm

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_capacity(torch.device("cuda"))[0] not in (10, 11),
    reason="SM100 GEMM PDL ordering",
)

LATE_NS = 200_000  # predecessor write delay: far longer than the GEMM's launch latency
THREADS = 128

CONFIGS = [  # (m, k, tile_m, tile_n, cluster_m, swap_ab)
    (256, 2048, 128, 128, 1, False),
    (256, 2048, 256, 128, 2, False),  # 2-CTA MMA
    (128, 1024, 128, 64, 2, False),  # 2-CTA, 64 rows per CTA
    (64, 2048, 128, 64, 1, True),
    (2048, 2048, 128, 128, 1, False),  # more tiles than CTAs
]


@cute.kernel
def _late_copy_kernel(mSrc: cute.Tensor, mDst: cute.Tensor, delay_ns: Int32):
    # Order after the prior kernels, release the dependents at once, then write mDst only
    # after delay_ns: a dependent load issued before its griddepcontrol.wait reads old data.
    cute.arch.griddepcontrol_wait()
    cute.arch.griddepcontrol_launch_dependents()
    t0 = cute.arch.globaltimer()
    t = t0
    while t - t0 < delay_ns:
        t = cute.arch.globaltimer()
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    nblk, _, _ = cute.arch.grid_dim()
    for i in cutlass.range(bidx * THREADS + tidx, mSrc.shape[0], nblk * THREADS, unroll=1):
        mDst[i] = mSrc[i]


@cute.jit
def _late_copy(mSrc: cute.Tensor, mDst: cute.Tensor, delay_ns: Int32, stream):
    _late_copy_kernel(mSrc, mDst, delay_ns).launch(
        grid=(16, 1, 1), block=(THREADS, 1, 1), stream=stream, use_pdl=True
    )


_late_copy_fn = None


def late_copy(src: torch.Tensor, dst: torch.Tensor):
    """dst.copy_(src) by a PDL kernel that lets the next kernel start long before it writes."""
    global _late_copy_fn
    if _late_copy_fn is None:
        n = cute.sym_int()
        _late_copy_fn = cute.compile(
            _late_copy,
            make_fake_tensor(cutlass.Uint8, (n,)),
            make_fake_tensor(cutlass.Uint8, (n,)),
            Int32(0),
            make_fake_stream(),
            options="--enable-tvm-ffi",
        )
    _late_copy_fn(src.view(-1).view(torch.uint8), dst.view(-1).view(torch.uint8), LATE_NS)


@pytest.mark.parametrize("operand", ["A", "B"])
@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("m,k,tile_m,tile_n,cluster_m,swap_ab", CONFIGS)
def test_gemm_pdl_waits_for_operands(m, k, tile_m, tile_n, cluster_m, swap_ab, dynamic, operand):
    torch.manual_seed(0)
    cfg = GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=dynamic,
        swap_ab=swap_ab,
        device_capacity=get_device_capacity(torch.device("cuda"))[0],
    )
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    W = torch.randn(k, k, device="cuda", dtype=torch.bfloat16) / k**0.5
    ref = gemm(x, W, config=cfg, tuned=False)
    torch.testing.assert_close(ref.float(), x.float() @ W.float(), atol=2e-2, rtol=2e-2)
    for _ in range(3):
        src = x if operand == "A" else W
        late = torch.full_like(src, float("nan"))
        late_copy(src, late)
        a, b = (late, W) if operand == "A" else (x, late)
        out = gemm(a, b, config=cfg, tuned=False)
        assert torch.equal(out, ref)
