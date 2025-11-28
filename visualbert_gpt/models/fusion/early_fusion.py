import torch as th
import torch.nn as nn
from .base_fusion import BaseFusion

class EarlyFusion(BaseFusion):
    '''
    Just concatenate text <SEP> vis and pass it to a transformer.
    aka solve a black box using another blackbox :)
    '''
    def forward(self, text_embeds, vis_embeds, attn_mask_text=None, attn_mask_vis=None):
        print("text_embeds = ", text_embeds.shape)
        print("vis_embeds = ", vis_embeds.shape)
        print("attn_mask = ", attn_mask_text.shape)
        print("attn_mask_vis = ", attn_mask_vis.shape)
        fused_embeds = th.cat([text_embeds, vis_embeds], dim = 1)
        if attn_mask_text is not None and attn_mask_vis is not None:
            fused_mask = th.cat([attn_mask_text, attn_mask_vis], dim = 1)
            return fused_embeds, fused_mask
        return fused_embed