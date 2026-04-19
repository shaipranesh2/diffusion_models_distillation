from . import flash_attn_interface


def flash_attn_qkvpacked_func(qkv, dropout_p=0.0, causal=False):
    return flash_attn_interface.flash_attn_qkvpacked_func(
        qkv, dropout_p=dropout_p, causal=causal
    )
