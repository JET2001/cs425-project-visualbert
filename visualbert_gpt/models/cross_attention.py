import torch.nn as nn


class VisionCrossAttention(nn.Module):
    def __init__(self, dim, heads = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first = True)
        self.ln = nn.LayerNorm(dim)
    
    def forward(self, cls, vis, vis_mask):
        q = cls.unsqueeze(1)
        k = v = vis
        key_padding_mask = ~vis_mask
        out, _ = self.attn(q, k, v, key_padding_mask=key_padding_mask)
        out = out.squeeze(1)
        assert len(out.shape) == 2, f"{out.shape}"
        return self.ln(out + cls)
