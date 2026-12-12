import math

import pytest
import torch
import torch.nn.functional as F

from scratch import sdpa

torch.manual_seed(0)


def rand(b=2, h=3, sq=5, sk=5, d=8, dtype=torch.float32):
    return (torch.randn(b, h, sq, d, dtype=dtype), torch.randn(b, h, sk, d, dtype=dtype), torch.randn(b, h, sk, d, dtype=dtype))


def test_shape_and_plain_attention_matches_pytorch():
    q, k, v = rand(sq=4, sk=7)
    out = sdpa(q, k, v)
    assert out.shape == (2, 3, 4, 8)
    assert torch.allclose(out, F.scaled_dot_product_attention(q, k, v), atol=1e-5)


def test_causal_matches_pytorch():
    q, k, v = rand(sq=6, sk=6)
    assert torch.allclose(sdpa(q, k, v, causal=True), F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=1e-5)


def test_causal_first_token_only_sees_itself_and_future_cannot_leak():
    q, k, v = rand(sq=5, sk=5)
    out = sdpa(q, k, v, causal=True)
    assert torch.allclose(out[:, :, 0], v[:, :, 0], atol=1e-6)                 # query 0 only sees key 0
    v2 = v.clone()
    v2[:, :, 3:] += 100.0                                                       # change the future of positions 0..2
    k2 = k.clone()
    k2[:, :, 3:] += 100.0
    assert torch.allclose(sdpa(q, k2, v2, causal=True)[:, :, :3], out[:, :, :3], atol=1e-5)


def test_key_padding_mask_matches_pytorch():
    q, k, v = rand(sq=4, sk=6)
    pad = torch.tensor([[False] * 6, [False, False, False, False, True, True]])
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
    assert torch.allclose(sdpa(q, k, v, key_padding_mask=pad), ref, atol=1e-5)


def test_padding_keys_have_no_influence():
    q, k, v = rand(sq=3, sk=6)
    pad = torch.tensor([[False, False, False, False, True, True]] * 2)
    base = sdpa(q, k, v, key_padding_mask=pad)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4:], v2[:, :, 4:] = 1e4, -1e4                                      # garbage in the padded slots
    assert torch.allclose(sdpa(q, k2, v2, key_padding_mask=pad), base, atol=1e-5)


def test_causal_and_padding_together():
    q, k, v = rand(sq=5, sk=5)
    pad = torch.tensor([[False, False, False, True, True], [False] * 5])
    out = sdpa(q, k, v, causal=True, key_padding_mask=pad)
    allowed = torch.tril(torch.ones(5, 5, dtype=torch.bool))[None, None] & (~pad)[:, None, None, :]
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
    assert torch.allclose(out, ref, atol=1e-5)


def test_fully_masked_rows_give_zeros_not_nan():
    q, k, v = rand(sq=4, sk=4)
    pad = torch.tensor([[True, True, False, False], [False] * 4])               # left padding + causal: rows 0,1 of batch 0 see nothing
    out = sdpa(q, k, v, causal=True, key_padding_mask=pad)
    assert not torch.isnan(out).any()
    assert torch.count_nonzero(out[0, :, :2]) == 0
    assert torch.allclose(out[1], F.scaled_dot_product_attention(q, k, v, is_causal=True)[1], atol=1e-5)


def test_attention_weights_form_a_probability_distribution():
    q, k, _ = rand(sq=4, sk=4)
    v = torch.ones(2, 3, 4, 8)                                                  # all-ones values: output = sum of weights = 1
    pad = torch.tensor([[False, False, True, True]] * 2)
    assert torch.allclose(sdpa(q, k, v, causal=True, key_padding_mask=pad)[:, :, 1:], torch.ones(2, 3, 3, 8), atol=1e-6)


def test_scaling_by_sqrt_head_dim():
    # one query and two keys that differ in the first coordinate only: softmax([s1, s2]) with s = q.k / sqrt(d)
    d = 16
    q = torch.zeros(1, 1, 1, d)
    q[..., 0] = 2.0
    k = torch.zeros(1, 1, 2, d)
    k[0, 0, 0, 0], k[0, 0, 1, 0] = 3.0, 1.0
    v = torch.tensor([[[[1.0], [0.0]]]]).expand(1, 1, 2, 1)
    s = torch.tensor([6.0, 2.0]) / math.sqrt(d)
    expected = torch.softmax(s, dim=0)[0]
    assert sdpa(q, k, v).item() == pytest.approx(expected.item(), abs=1e-6)


def test_cross_attention_lengths_and_float16():
    q, k, v = rand(sq=3, sk=9, dtype=torch.float16)
    out = sdpa(q, k, v)
    assert out.shape == (2, 3, 3, 8) and out.dtype == torch.float16 and not torch.isnan(out).any()


def test_gradients_flow():
    q, k, v = [t.requires_grad_() for t in rand()]
    sdpa(q, k, v, causal=True).sum().backward()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))
