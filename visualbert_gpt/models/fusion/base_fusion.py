'''
This is an Abstract Base Class for the Fusion
THis module is used for fusion ablations 
'''

import torch.nn as nn
from abc import ABC

class BaseFusion(ABC, nn.Module):
    '''
    Base class for the fusion of representations between text embeddings and image embeddings
    '''

    def forward(self, text_embeds, vis_embeds, attn_mask_text=None, attn_mask_vis = None):
        raise NotImplementedError