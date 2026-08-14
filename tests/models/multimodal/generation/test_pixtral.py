# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, Any

import pytest
import torch
from mistral_common.multimodal import download_image
from mistral_common.protocol.instruct.chunk import ImageURLChunk
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.multimodal import image_from_chunk
from transformers import AutoProcessor

import vllm.envs as envs
from vllm import SamplingParams, TextPrompt, TokensPrompt
from vllm.inputs import MultiModalDataBuiltins
from vllm.logprobs import Logprob, SampleLogprobs
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.platforms import current_platform

from ....utils import VLLM_PATH, large_gpu_test
from ...utils import check_logprobs_close, dummy_hf_overrides

if TYPE_CHECKING:
    from _typeshed import StrPath

PIXTRAL_ID = "mistralai/Pixtral-12B-2409"
MISTRAL_SMALL_3_1_ID = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"
MINISTRAL_3B_ID = "mistralai/Ministral-3-3B-Instruct-2512"

MODELS = [PIXTRAL_ID, MISTRAL_SMALL_3_1_ID]

IMG_URLS = [
    "237-400x300.jpg",  # "https://huggingface.co/datasets/Isotr0py/mistral-test-images/resolve/main/237-400x300.jpg",
    "231-200x300.jpg",  # "https://huggingface.co/datasets/Isotr0py/mistral-test-images/resolve/main/237-400x300.jpg",
    "27-500x500.jpg",  # "https://huggingface.co/datasets/Isotr0py/mistral-test-images/resolve/main/237-400x300.jpg",
    "17-150x600.jpg",  # "https://huggingface.co/datasets/Isotr0py/mistral-test-images/resolve/main/237-400x300.jpg",
]
PROMPT = "Describe each image in one short sentence."


def _create_msg_format(urls: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": PROMPT,
                }
            ]
            + [{"type": "image_url", "image_url": {"url": url}} for url in urls],
        }
    ]


def _create_msg_format_hf(urls: list[str]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "content": PROMPT,
                },
                *({"type": "image", "image": download_image(url)} for url in urls),
            ],
        }
    ]


def _create_engine_inputs(urls: list[str]) -> TokensPrompt:
    msg = _create_msg_format(urls)

    tokenizer = MistralTokenizer.from_model("pixtral")

    request = ChatCompletionRequest(messages=msg)  # type: ignore[type-var]
    tokenized = tokenizer.encode_chat_completion(request)

    engine_inputs = TokensPrompt(prompt_token_ids=tokenized.tokens)

    images = []
    for chunk in request.messages[0].content:
        if isinstance(chunk, ImageURLChunk):
            images.append(image_from_chunk(chunk))

    mm_data = MultiModalDataBuiltins(image=images)
    engine_inputs["multi_modal_data"] = mm_data

    return engine_inputs


def _create_engine_inputs_hf(urls: list[str]) -> TextPrompt:
    msg = _create_msg_format_hf(urls)

    tokenizer = AutoProcessor.from_pretrained("mistral-community/pixtral-12b")
    prompt = tokenizer.apply_chat_template(msg)

    images = []
    for chunk in msg[0]["content"]:
        if chunk["type"] == "image":
            images.append(chunk["image"])

    mm_data = MultiModalDataBuiltins(image=images)
    engine_inputs = TextPrompt(prompt=prompt, multi_modal_data=mm_data)

    return engine_inputs


SAMPLING_PARAMS = SamplingParams(max_tokens=512, temperature=0.0, logprobs=5)
LIMIT_MM_PER_PROMPT = dict(image=4)

MAX_MODEL_LEN = [8192, 65536]

FIXTURES_PATH = VLLM_PATH / "tests/models/fixtures"
assert FIXTURES_PATH.exists()

FIXTURE_LOGPROBS_CHAT = {
    PIXTRAL_ID: FIXTURES_PATH / "pixtral_chat.json",
    MISTRAL_SMALL_3_1_ID: FIXTURES_PATH / "mistral_small_3_chat.json",
    MINISTRAL_3B_ID: FIXTURES_PATH / "ministral_3b_chat.json",
}

OutputsLogprobs = list[tuple[list[int], str, SampleLogprobs | None]]


def _get_encoder_cudagraph_stats(worker: Any) -> dict[str, Any]:
    manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None
    return manager.get_cumulative_stats()


def _get_encoder_attention_backend(worker: Any) -> str:
    model = worker.model_runner.get_model()
    attention = model.vision_encoder._attention.varlen_attn
    assert attention is not None
    return attention.attn_backend.name


def _check_encoder_cudagraph_outputs(worker: Any) -> dict[str, int]:
    model = worker.model_runner.get_model()
    manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None
    assert manager.max_batch_size == 2

    # Dummy weights are initialized with a much larger range than real vision
    # weights, which makes small backend differences swamp the comparison.
    # Reinitialize only the vision path; captured graphs retain these pointers.
    roots = [model.vision_encoder, model.vision_language_adapter]
    if model.pre_mm_projector_norm is not None:
        roots.append(model.pre_mm_projector_norm)
    if model.patch_merger is not None:
        roots.append(model.patch_merger)

    seen_parameters: set[int] = set()
    parameter_index = 0
    with torch.no_grad():
        for root in roots:
            for parameter in root.parameters():
                if id(parameter) in seen_parameters:
                    continue
                seen_parameters.add(id(parameter))
                generator = torch.Generator(device=parameter.device)
                generator.manual_seed(1234 + parameter_index)
                parameter.uniform_(-0.02, 0.02, generator=generator)
                parameter_index += 1

        for root in roots:
            for module in root.modules():
                if isinstance(module, RMSNorm):
                    module.weight.fill_(1)

    device = model.vision_encoder.device
    patch_size = model.vision_args.patch_size
    merge_size = model._encoder_spatial_merge_size
    image_generator = torch.Generator(device="cpu")
    image_generator.manual_seed(4321)

    def make_image(output_grid: tuple[int, int]) -> torch.Tensor:
        grid_h = output_grid[0] * merge_size
        grid_w = output_grid[1] * merge_size
        return torch.randn(
            model.vision_args.num_channels,
            grid_h * patch_size,
            grid_w * patch_size,
            generator=image_generator,
        ).to(device)

    images = [make_image((2, 4)), make_image((3, 2))]
    max_budget = manager.token_budgets[-1]
    max_output_side = model.vision_encoder.max_patches_per_side // merge_size
    assert max_output_side**2 > max_budget
    oversized_h = min(math.isqrt(max_budget) + 1, max_output_side)
    oversized_w = (max_budget + oversized_h) // oversized_h
    assert oversized_h * oversized_w > max_budget
    assert oversized_w <= max_output_side
    oversized_image = make_image((oversized_h, oversized_w))

    before = manager.get_cumulative_stats()
    cases = (
        images,
        [images[1]],
        [images[0], oversized_image],
    )
    for case in cases:
        with torch.inference_mode():
            expected = model.embed_multimodal(images=case)
            actual = manager.execute({"images": case})
        assert len(actual) == len(expected)
        for actual_item, expected_item in zip(actual, expected):
            torch.testing.assert_close(
                actual_item.float(),
                expected_item.float(),
                rtol=0.03,
                atol=0.03,
            )

    after = manager.get_cumulative_stats()
    return {
        "graph_hits": after["graph_hits"] - before["graph_hits"],
        "graph_misses": after["graph_misses"] - before["graph_misses"],
    }


# For the test author to store golden output in JSON
def _dump_outputs_w_logprobs(
    outputs: OutputsLogprobs,
    filename: "StrPath",
) -> None:
    json_data = [
        (
            tokens,
            text,
            [
                {k: asdict(v) for k, v in token_logprobs.items()}
                for token_logprobs in (logprobs or [])
            ],
        )
        for tokens, text, logprobs in outputs
    ]

    with open(filename, "w") as f:
        json.dump(json_data, f)


def load_outputs_w_logprobs(filename: "StrPath") -> OutputsLogprobs:
    with open(filename, "rb") as f:
        json_data = json.load(f)

    return [
        (
            tokens,
            text,
            [
                {int(k): Logprob(**v) for k, v in token_logprobs.items()}
                for token_logprobs in logprobs
            ],
        )
        for tokens, text, logprobs in json_data
    ]


@large_gpu_test(min_gb=80)
@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_model_len", MAX_MODEL_LEN)
@pytest.mark.parametrize("dtype", ["bfloat16"])
def test_chat(
    vllm_runner, max_model_len: int, model: str, dtype: str, local_asset_server
) -> None:
    if (
        model == MISTRAL_SMALL_3_1_ID
        and max_model_len == 65536
        and current_platform.is_rocm()
    ):
        pytest.skip(
            "OOM on ROCm: 24B model with 65536 context length exceeds GPU memory"
        )

    EXPECTED_CHAT_LOGPROBS = load_outputs_w_logprobs(FIXTURE_LOGPROBS_CHAT[model])
    with vllm_runner(
        model,
        dtype=dtype,
        tokenizer_mode="mistral",
        load_format="mistral",
        config_format="mistral",
        max_model_len=max_model_len,
        limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
    ) as vllm_model:
        outputs = []

        urls_all = [local_asset_server.url_for(u) for u in IMG_URLS]
        msgs = [
            _create_msg_format(urls_all[:1]),
            _create_msg_format(urls_all[:2]),
            _create_msg_format(urls_all),
        ]
        for msg in msgs:
            output = vllm_model.llm.chat(msg, sampling_params=SAMPLING_PARAMS)

            outputs.extend(output)

    logprobs = vllm_runner._final_steps_generate_w_logprobs(outputs)
    # Remove last `None` prompt_logprobs to compare with fixture
    for i in range(len(logprobs)):
        assert logprobs[i][-1] is None
        logprobs[i] = logprobs[i][:-1]
    check_logprobs_close(
        outputs_0_lst=EXPECTED_CHAT_LOGPROBS,
        outputs_1_lst=logprobs,
        name_0="h100_ref",
        name_1="output",
    )


@large_gpu_test(min_gb=16)
@pytest.mark.parametrize("dtype", ["bfloat16"])
def test_chat_consolidated(vllm_runner, dtype: str, local_asset_server) -> None:
    EXPECTED_CHAT_LOGPROBS = load_outputs_w_logprobs(
        FIXTURE_LOGPROBS_CHAT[MINISTRAL_3B_ID]
    )
    with vllm_runner(
        MINISTRAL_3B_ID,
        dtype=dtype,
        tokenizer_mode="mistral",
        load_format="mistral",
        config_format="mistral",
        max_model_len=8192,
        limit_mm_per_prompt=LIMIT_MM_PER_PROMPT,
    ) as vllm_model:
        outputs = []
        urls_all = [local_asset_server.url_for(u) for u in IMG_URLS]
        msgs = [
            _create_msg_format(urls_all[:1]),
            _create_msg_format(urls_all[:2]),
            _create_msg_format(urls_all),
        ]
        for msg in msgs:
            output = vllm_model.llm.chat(msg, sampling_params=SAMPLING_PARAMS)
            outputs.extend(output)

    logprobs = vllm_runner._final_steps_generate_w_logprobs(outputs)
    for i in range(len(logprobs)):
        assert logprobs[i][-1] is None
        logprobs[i] = logprobs[i][:-1]
    check_logprobs_close(
        outputs_0_lst=EXPECTED_CHAT_LOGPROBS,
        outputs_1_lst=logprobs,
        name_0="h100_ref",
        name_1="output",
    )


# Native Pixtral needs Mistral chat templating to insert a variable-length
# image-token grid for each input resolution. The shared test_vit_cudagraph.py
# harness accepts only static string prompts, so this coverage stays here.
@large_gpu_test(min_gb=16)
@pytest.mark.core_model
@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize(
    ("model_id", "token_budget", "mm_encoder_attn_backend"),
    [
        pytest.param(
            MINISTRAL_3B_ID,
            512,
            "FLASH_ATTN",
            id="ministral3-patch-merge-flash-attn",
        ),
        pytest.param(
            PIXTRAL_ID,
            1024,
            "FLASHINFER",
            id="pixtral-flashinfer",
        ),
    ],
)
def test_native_pixtral_encoder_cudagraph(
    vllm_runner,
    local_asset_server,
    monkeypatch,
    model_id: str,
    token_budget: int,
    mm_encoder_attn_backend: str,
) -> None:
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    # The large-GPU marker queries CUDA memory during collection, so workers
    # must not be forked from the CUDA-initialized pytest process.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Exercise encoder graph capture and replay through Model Runner V2.
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    envs.disable_envs_cache()

    try:
        with vllm_runner(
            model_id,
            dtype="bfloat16",
            tokenizer_mode="mistral",
            config_format="mistral",
            load_format="dummy",
            max_model_len=4096,
            limit_mm_per_prompt={"image": 2},
            mm_encoder_attn_backend=mm_encoder_attn_backend,
            hf_overrides=partial(
                dummy_hf_overrides,
                model_arch="PixtralForConditionalGeneration",
            ),
            compilation_config={
                "cudagraph_mm_encoder": True,
                "encoder_cudagraph_token_budgets": [token_budget],
                "encoder_cudagraph_max_vision_items_per_batch": 2,
            },
        ) as vllm_model:
            assert vllm_model.llm.llm_engine.vllm_config.use_v2_model_runner
            actual_backend = vllm_model.llm.collective_rpc(
                _get_encoder_attention_backend
            )[0]
            assert actual_backend == mm_encoder_attn_backend
            urls = [local_asset_server.url_for(url) for url in IMG_URLS[:2]]
            outputs = vllm_model.llm.chat(
                _create_msg_format(urls),
                sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
            )
            stats = vllm_model.llm.collective_rpc(_get_encoder_cudagraph_stats)[0]
            parity_stats = vllm_model.llm.collective_rpc(
                _check_encoder_cudagraph_outputs
            )[0]

        assert len(outputs) == 1
        assert len(outputs[0].outputs[0].token_ids) == 1
        assert stats["graph_hits"] == len(urls)
        assert stats["graph_misses"] == 0
        assert parity_stats == {"graph_hits": 4, "graph_misses": 1}
    finally:
        envs.disable_envs_cache()
