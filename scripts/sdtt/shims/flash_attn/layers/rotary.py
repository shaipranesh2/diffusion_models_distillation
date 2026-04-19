import torch


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb_qkv_(qkv, cos, sin):
    # qkv shape: [..., 3, heads, dim]
    # In the MDLM path, qkv is [batch, seqlen, 3, heads, dim] and
    # cos/sin are passed in as [seqlen, dim/2].
    if cos.dim() == 2:
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        cos = cos.unsqueeze(0).unsqueeze(-2)
        sin = sin.unsqueeze(0).unsqueeze(-2)
    q = qkv[..., 0, :, :]
    k = qkv[..., 1, :, :]
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    qkv[..., 0, :, :] = q_rot
    qkv[..., 1, :, :] = k_rot
    return qkv
