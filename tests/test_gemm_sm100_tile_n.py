# Copyright (c) 2026, QuACK team.
"""SM100 dense GEMM at tile_n widths that are multiples of 16 but not of 32."""

import math

import pytest
import torch

import cutlass

from quack.gemm_config import GemmConfig
from quack.gemm_default_epi import GemmDefaultSm100
from quack.gemm_interface import gemm, gemm_add

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="SM100-family tcgen05 GEMM",
)

WIDTHS = [48, 80, 112, 144, 176, 208, 240]
# (tile_m, cluster_m): 1-CTA M=128, 2-CTA M=128, 2-CTA M=256
TILES = [(128, 1), (128, 2), (256, 2)]


def _can_implement(ab_dtype, tile, cluster_m, b_major="k"):
    return GemmDefaultSm100.can_implement(
        ab_dtype,
        ab_dtype,
        cutlass.Float32,
        cutlass.BFloat16,
        tile,
        (cluster_m, 1),
        1024,
        1024,
        1024,
        1,
        "k",
        b_major,
        "n",
    )


def test_dense_tile_n_validation():
    for tile_n in WIDTHS + [16, 32, 256]:
        for tile_m, cluster_m in TILES:
            assert _can_implement(cutlass.Float8E4M3FN, (tile_m, tile_n), cluster_m)
        assert _can_implement(cutlass.BFloat16, (128, tile_n), 1)
        assert _can_implement(cutlass.BFloat16, (128, tile_n), 1, b_major="n")
        assert _can_implement(cutlass.Float8E4M3FN, (128, tile_n), 1, b_major="n")
    for tile_n in (8, 40, 264):
        assert not _can_implement(cutlass.BFloat16, (128, tile_n), 1)
    # 2-CTA with N % 32 != 0: 8-bit K-major B only.
    for tile_m in (128, 256):
        assert not _can_implement(cutlass.BFloat16, (tile_m, 80), 2)
        assert not _can_implement(cutlass.Float8E4M3FN, (tile_m, 80), 2, b_major="n")
        assert _can_implement(cutlass.BFloat16, (tile_m, 96), 2)
        assert _can_implement(cutlass.Float8E4M3FN, (tile_m, 96), 2, b_major="n")


def _config(tile_m, tile_n, cluster_m, swap_ab=False):
    return GemmConfig(
        tile_m=tile_m,
        tile_n=tile_n,
        cluster_m=cluster_m,
        cluster_n=1,
        swap_ab=swap_ab,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=torch.cuda.get_device_capability()[0],
    )


@pytest.mark.parametrize("swap_ab", [False, True])
@pytest.mark.parametrize("tile_n", WIDTHS)
@pytest.mark.parametrize(
    "dtype,tile_m,cluster_m",
    [(torch.bfloat16, 128, 1)] + [(torch.float8_e4m3fn, tm, cm) for tm, cm in TILES],
)
def test_gemm_tile_n_multiple_of_16(dtype, tile_m, cluster_m, tile_n, swap_ab):
    # M and N are ragged for every tile shape (partial last tiles on both sides).
    M, N, K = 300, 1000, 512
    torch.manual_seed(0)
    A = (torch.randn(M, K, device="cuda") / math.sqrt(math.sqrt(K))).to(dtype)
    B = (torch.randn(N, K, device="cuda") / math.sqrt(math.sqrt(K))).to(dtype).mT
    cfg = _config(tile_m, tile_n, cluster_m, swap_ab)
    out = gemm(A, B, out_dtype=torch.bfloat16, config=cfg, tuned=False)
    ref = A.float() @ B.float()
    torch.testing.assert_close(out.float(), ref, atol=ref.abs().max().item() * 2**-7, rtol=1e-2)


@pytest.mark.parametrize("tile_n", WIDTHS)
@pytest.mark.parametrize("tile_m,cluster_m", [(128, 1)])
def test_gemm_add_tile_n_multiple_of_16(tile_m, cluster_m, tile_n):
    # Epilogue C loads (TMA, per epi subtile) at the same widths, n-major B.
    M, N, K = 300, 1000, 512
    torch.manual_seed(0)
    A = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(K, N, device="cuda", dtype=torch.bfloat16) / math.sqrt(K)
    C = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
    cfg = _config(tile_m, tile_n, cluster_m)
    out = gemm_add(A, B, C, alpha=1.25, beta=0.5, config=cfg, tuned=False)
    ref = 1.25 * (A.float() @ B.float()) + 0.5 * C.float()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
