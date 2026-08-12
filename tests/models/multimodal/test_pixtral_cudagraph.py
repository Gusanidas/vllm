# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.pixtral import (
    PixtralForConditionalGeneration,
    _build_patch_merge_gather_idx,
    _gather_merged_patches,
    _get_packed_freqs_cis,
    _patchify_images,
    get_sub_grids,
    position_meshgrid,
    precompute_freqs_cis_2d,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum

pytestmark = pytest.mark.core_model


def _get_encoder_cudagraph_config(attention: SimpleNamespace):
    model = SimpleNamespace(
        vision_encoder=SimpleNamespace(
            _attention=SimpleNamespace(varlen_attn=attention)
        ),
        patch_merger=None,
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=128)),
    )
    return PixtralForConditionalGeneration.get_encoder_cudagraph_config(model)


def test_torch_sdpa_rejected_for_encoder_cudagraph() -> None:
    attention = SimpleNamespace(
        attn_backend=AttentionBackendEnum.TORCH_SDPA,
        fp8_enabled=False,
        _fp8_dynamic_scale=False,
    )

    with pytest.raises(ValueError, match="do not support the TORCH_SDPA"):
        _get_encoder_cudagraph_config(attention)


@pytest.mark.parametrize("fp8_dynamic_scale", [False, True])
def test_fp8_rejected_for_encoder_cudagraph(fp8_dynamic_scale: bool) -> None:
    attention = SimpleNamespace(
        attn_backend=AttentionBackendEnum.FLASHINFER,
        fp8_enabled=True,
        _fp8_dynamic_scale=fp8_dynamic_scale,
    )

    with pytest.raises(ValueError, match="--mm-encoder-attn-dtype=fp8"):
        _get_encoder_cudagraph_config(attention)


def test_non_fp8_allowed_for_encoder_cudagraph() -> None:
    attention = SimpleNamespace(
        attn_backend=AttentionBackendEnum.FLASHINFER,
        fp8_enabled=False,
        _fp8_dynamic_scale=False,
    )

    config = _get_encoder_cudagraph_config(attention)
    assert config.modalities == ["image"]


def test_patchify_images_preserves_row_major_patch_order() -> None:
    images = [
        torch.arange(16).view(1, 4, 4),
        torch.arange(100, 108).view(1, 4, 2),
    ]

    actual = _patchify_images(images, patch_size=2)
    expected = torch.tensor(
        [
            [[[0, 1], [4, 5]]],
            [[[2, 3], [6, 7]]],
            [[[8, 9], [12, 13]]],
            [[[10, 11], [14, 15]]],
            [[[100, 101], [102, 103]]],
            [[[104, 105], [106, 107]]],
        ]
    )

    torch.testing.assert_close(actual, expected)


def test_patch_merge_gather_idx_handles_heterogeneous_grids() -> None:
    actual = _build_patch_merge_gather_idx([(2, 4), (4, 2)], 2)
    expected = torch.tensor([0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])

    torch.testing.assert_close(actual, expected)


def test_packed_rope_matches_eager_positions_for_heterogeneous_grids() -> None:
    grid_hws = [(2, 4), (4, 2)]
    freqs_cis = precompute_freqs_cis_2d(
        dim=8,
        height=4,
        width=4,
        theta=10_000,
    )

    actual = _get_packed_freqs_cis(freqs_cis, grid_hws)
    patch_grids = [torch.empty(1, 1, h, w) for h, w in grid_hws]
    positions = position_meshgrid(patch_grids)
    expected = freqs_cis[positions[:, 0], positions[:, 1]]

    torch.testing.assert_close(actual, expected)


def test_gather_merged_patches_matches_eager_layout() -> None:
    grid_hws = [(2, 4), (4, 2)]
    hidden_states = torch.arange(16 * 3, dtype=torch.float32).view(16, 3)
    gather_idx = _build_patch_merge_gather_idx(grid_hws, 2)

    actual = _gather_merged_patches(hidden_states, gather_idx, 2)
    eager_sub_grids = get_sub_grids(hidden_states, grid_hws, 2)
    expected = torch.cat(
        [grid.view(-1, grid.shape[-1]).t() for grid in eager_sub_grids]
    )

    torch.testing.assert_close(actual, expected)
