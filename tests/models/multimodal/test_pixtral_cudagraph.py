# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention import MMEncoderAttention
from vllm.model_executor.models.pixtral import (
    PixtralForConditionalGeneration,
    _build_encoder_cu_seqlens,
    _build_patch_merge_gather_idx,
    _EncoderCudaGraphPaddingDescriptor,
    _gather_merged_patches,
    _get_encoder_cudagraph_max_seqlen,
    _get_packed_freqs_cis,
    _pad_encoder_cudagraph_cu_seqlens,
    _pad_encoder_cudagraph_max_seqlen,
    _pad_encoder_cudagraph_sequence_lengths,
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
            _attention=SimpleNamespace(varlen_attn=attention, tp_size=1)
        ),
        vision_args=SimpleNamespace(hidden_size=128),
        patch_merger=None,
        config=SimpleNamespace(text_config=SimpleNamespace(hidden_size=128)),
        _encoder_cudagraph_padding_descriptors={},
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


@pytest.mark.parametrize(
    "attn_backend",
    [AttentionBackendEnum.FLASH_ATTN, AttentionBackendEnum.TRITON_ATTN],
)
def test_encoder_cudagraph_padding_adds_tail_sequence(attn_backend) -> None:
    capture_raw = _build_encoder_cu_seqlens([(2, 3), (1, 4)], max_num_sequences=3)
    replay_raw = _build_encoder_cu_seqlens([(1, 2)], max_num_sequences=3)
    descriptor = _EncoderCudaGraphPaddingDescriptor(
        total_rows=int(capture_raw[-1]), tail_sequence_idx=2
    )
    dst = torch.from_numpy(capture_raw.copy())
    src = torch.from_numpy(replay_raw)

    _pad_encoder_cudagraph_cu_seqlens(
        dst,
        src,
        descriptor,
        attn_backend,
        hidden_size_per_rank=4,
    )

    torch.testing.assert_close(dst, torch.tensor([0, 2, 2, 10], dtype=torch.int32))
    torch.testing.assert_close(dst.diff(), torch.tensor([2, 0, 8], dtype=torch.int32))
    assert dst[-1].item() == capture_raw[-1]


def test_flashinfer_encoder_cudagraph_padding_preserves_sections() -> None:
    hidden_size = 12
    tp_size = 3
    hidden_size_per_rank = hidden_size // tp_size
    capture_raw = _build_encoder_cu_seqlens([(2, 3), (1, 4)], max_num_sequences=3)
    replay_raw = _build_encoder_cu_seqlens([(1, 2), (1, 3)], max_num_sequences=3)
    descriptor = _EncoderCudaGraphPaddingDescriptor(
        total_rows=int(capture_raw[-1]), tail_sequence_idx=2
    )
    device = torch.device("cpu")
    dst_cu = MMEncoderAttention.maybe_recompute_cu_seqlens(
        AttentionBackendEnum.FLASHINFER,
        capture_raw,
        hidden_size,
        tp_size,
        device,
    )
    src_cu = MMEncoderAttention.maybe_recompute_cu_seqlens(
        AttentionBackendEnum.FLASHINFER,
        replay_raw,
        hidden_size,
        tp_size,
        device,
    )
    dst_lengths = MMEncoderAttention.maybe_compute_seq_lens(
        AttentionBackendEnum.FLASHINFER, capture_raw, device
    )
    src_lengths = MMEncoderAttention.maybe_compute_seq_lens(
        AttentionBackendEnum.FLASHINFER, replay_raw, device
    )
    assert dst_lengths is not None
    assert src_lengths is not None

    _pad_encoder_cudagraph_cu_seqlens(
        dst_cu,
        src_cu,
        descriptor,
        AttentionBackendEnum.FLASHINFER,
        hidden_size_per_rank,
    )
    _pad_encoder_cudagraph_sequence_lengths(dst_lengths, src_lengths, descriptor)

    section_size = dst_cu.numel() // 2
    tail_boundary = descriptor.tail_sequence_idx + 1
    expected_qko_total = descriptor.total_rows * hidden_size_per_rank
    torch.testing.assert_close(
        dst_cu[tail_boundary:section_size],
        torch.full_like(dst_cu[tail_boundary:section_size], expected_qko_total),
    )
    torch.testing.assert_close(
        dst_cu[section_size + tail_boundary :],
        torch.full_like(dst_cu[section_size + tail_boundary :], expected_qko_total * 3),
    )
    torch.testing.assert_close(
        dst_lengths[:3], torch.tensor([2, 3, 5], dtype=torch.int32)
    )
    torch.testing.assert_close(dst_lengths[3:], torch.zeros_like(dst_lengths[3:]))
    assert dst_lengths.sum().item() == descriptor.total_rows


@pytest.mark.parametrize(
    ("attn_backend", "expected"),
    [
        (AttentionBackendEnum.FLASH_ATTN, 2176),
        (AttentionBackendEnum.TRITON_ATTN, 2176),
        (AttentionBackendEnum.FLASHINFER, 4096),
    ],
)
def test_encoder_cudagraph_max_seqlen_covers_non_bucket_budget(
    attn_backend, expected
) -> None:
    descriptor = _EncoderCudaGraphPaddingDescriptor(
        total_rows=2176, tail_sequence_idx=2
    )
    dst = torch.tensor([1], dtype=torch.int32)
    src = torch.tensor([32], dtype=torch.int32)

    _pad_encoder_cudagraph_max_seqlen(dst, src, descriptor, attn_backend)

    assert dst.item() == expected
    assert dst.item() >= descriptor.total_rows
    assert _get_encoder_cudagraph_max_seqlen(attn_backend, 2176) == expected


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
