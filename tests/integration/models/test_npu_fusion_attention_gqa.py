"""NPU training-path parity for masked GQA without KV head expansion."""

import pytest
import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

pytest.importorskip("torch_npu")

from speculators.models.dflash.model_definitions import NpuFusedRMSNorm  # noqa: E402
from tests.integration import conftest as fixtures  # noqa: E402


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_npu_fused_rmsnorm_matches_qwen3_forward_and_backward():
    x = torch.randn(2, 32, 2048, device="npu:0", dtype=torch.bfloat16)
    outputs = []
    for norm_cls in (Qwen3RMSNorm, NpuFusedRMSNorm):
        norm = norm_cls(2048).to(device="npu:0", dtype=torch.bfloat16)
        hidden = x.detach().requires_grad_(True)
        output = norm(hidden)
        output.float().square().mean().backward()
        outputs.append((output.detach(), hidden.grad.detach(), norm.weight.grad.detach()))

    for reference, fused in zip(*outputs, strict=True):
        torch.testing.assert_close(fused, reference, atol=1e-4, rtol=1e-3)


@pytest.mark.skipif(not torch.npu.is_available(), reason="Ascend NPU unavailable")
def test_dflash_npu_gqa_matches_sdpa(monkeypatch):
    monkeypatch.setattr(fixtures.TINY_QWEN3_CONFIG, "num_key_value_heads", 1)
    samples = [
        fixtures.make_sample(
            seq_len=96,
            hidden_size=fixtures.HIDDEN_SIZE,
            vocab_size=fixtures.VOCAB_SIZE,
        ),
        fixtures.make_sample(
            seq_len=32,
            hidden_size=fixtures.HIDDEN_SIZE,
            vocab_size=fixtures.VOCAB_SIZE,
        ),
    ]
    batch = fixtures.make_batch(
        max_len=128, samples=samples, hidden_size=fixtures.HIDDEN_SIZE, device="npu:0"
    )
    results = {}
    for backend in ("sdpa", "npu_fusion_attention_gqa"):
        torch.manual_seed(123)
        model = fixtures.make_dflash_model(
            block_size=8, draft_attn_impl=backend, device="npu:0"
        )
        if backend == "npu_fusion_attention_gqa":
            assert isinstance(model.hidden_norm, NpuFusedRMSNorm)
        _, loss, _ = model(**batch, max_anchors=4)
        loss.backward()
        grad = model.layers[0].self_attn.k_proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        results[backend] = (loss.detach().float().cpu(), grad.detach().float().cpu())
        del model

    reference_loss, reference_grad = results["sdpa"]
    npu_loss, npu_grad = results["npu_fusion_attention_gqa"]
    torch.testing.assert_close(npu_loss, reference_loss, atol=1e-4, rtol=1e-3)
    torch.testing.assert_close(npu_grad, reference_grad, atol=1e-3, rtol=1e-2)
