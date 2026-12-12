"""Masked scaled dot-product attention written from scratch in plain PyTorch."""
import math

import torch


def sdpa(q, k, v, causal=False, key_padding_mask=None):
    """q: (B, H, Sq, D); k, v: (B, H, Sk, D); key_padding_mask: (B, Sk) bool, True = padding key to ignore.
    causal=True: query i sees keys 0..i only (assumes Sq == Sk). Returns (B, H, Sq, D).
    A query row with no visible key at all (e.g. only padding) returns zeros instead of NaN."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))               # (B, H, Sq, Sk)
    sq, sk = scores.shape[-2:]
    blocked = torch.zeros(1, 1, sq, sk, dtype=torch.bool, device=q.device)     # True = may not be attended
    if causal:                                                                 # key index j > query index i is the future
        future = torch.arange(sk, device=q.device)[None, :] > torch.arange(sq, device=q.device)[:, None]
        blocked = blocked | future[None, None]
    if key_padding_mask is not None:
        blocked = blocked | key_padding_mask.bool()[:, None, None, :]
    scores = scores.masked_fill(blocked, float("-inf"))
    weights = torch.softmax(scores, dim=-1)                                    # rows sum to 1 over allowed keys
    weights = weights.masked_fill(blocked.all(dim=-1, keepdim=True), 0.0)      # fully masked row -> zeros, not NaN
    return weights @ v
