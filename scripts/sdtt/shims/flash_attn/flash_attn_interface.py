import torch
import torch.nn.functional as F


def _sdpa(q, k, v, causal=False):
    # Inputs are [heads, seqlen, dim]. PyTorch SDPA expects [batch, heads, seqlen, dim].
    q = q.unsqueeze(0)
    k = k.unsqueeze(0)
    v = v.unsqueeze(0)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    return out.squeeze(0)


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, causal=False):
    # qkv: [batch, seqlen, 3, heads, dim] -> output [batch, seqlen, heads, dim]
    del dropout_p
    q, k, v = qkv.unbind(dim=2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=causal)
    return out.transpose(1, 2).contiguous()


def flash_attn_varlen_qkvpacked_func(
    qkv, cu_seqlens, max_seqlen, dropout_p=0.0, causal=False
):
    # qkv: [total_tokens, 3, heads, dim] -> output [total_tokens, heads, dim]
    del max_seqlen, dropout_p
    batch = cu_seqlens.numel() - 1
    outputs = []
    for i in range(batch):
        start = int(cu_seqlens[i].item())
        end = int(cu_seqlens[i + 1].item())
        q_i, k_i, v_i = qkv[start:end].unbind(dim=1)
        q_i = q_i.transpose(0, 1)
        k_i = k_i.transpose(0, 1)
        v_i = v_i.transpose(0, 1)
        out_i = _sdpa(q_i, k_i, v_i, causal=causal)
        outputs.append(out_i.transpose(0, 1))
    return torch.cat(outputs, dim=0).contiguous()
