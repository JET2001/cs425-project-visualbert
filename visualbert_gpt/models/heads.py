from typing import Callable, List
import torch as th
import torch.nn as nn
import torch.nn.functional as F

class CorefBCEHead(nn.Module):
    '''
    Multi-label coref: predict which catalog objects are referred to.
    '''
    def __init__(self, hidden_size: int, num_objects:int, dropout:float, device):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_objects =num_objects
        self.dropout = dropout
        self.device = device
        self.mlp = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.num_objects)
        ).to(self.device)
    
    def forward(self, x):
        return self.mlp(x)

class CorefCEHead(nn.Module):
    '''
    Single-label coreference
    '''
    def __init__(self, hidden_size: int, num_objects:int, dropout:float):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_objects = num_objects
        self.dropout = dropout
        self.mlp = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.num_objects)
        )
    def forward(self, x):
        return self.mlp(x)

class SlotCEHead(nn.Module):
    '''
    Closed set single label slot eg. "type", "sleeve" if categorical
    Input: x [B,H]
    Output: logits [B,C]
    '''
    def __init__(self, hidden_size: int, num_classes:int, dropout:float, device:str):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.num_classes = num_classes
        self.mlp = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.num_classes)
        ).to(device)
    def forward(self, x):
        return self.mlp(x)
    
class SlotBCEHead(nn.Module):
    '''
    Multi-label slot (e.g. attributes can be multi-hot)
    Input: x [B,H]
    Output: logits [B,C] (use BCEWithLogits)
    '''
    def __init__(self, hidden_size: int, dropout:float, device:str):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.device = device
        self.mlp = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.num_classes)
        ).to(self.device)

    def forward(self, x):
        return self.net(x)
    
class CorefHeadVis(nn.Module):
    def __init__(self, hidden_size: int, device, use_cls_skip =True, p = 0.1, init_list: List[Callable] = []):
        super().__init__()
        self.use_cls_skip =use_cls_skip
        in_dim = hidden_size *2 
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_size),
            nn.GELU(),
            nn.Dropout(p),
            nn.Linear(hidden_size,1)
        ).to(device)

        if init_list is not None and len(init_list) > 0:
            for init in init_list:
                init(self.mlp)
    def forward(self, vis_tokens, cls_emb=None):
        if self.use_cls_skip:
            assert cls_emb is not None
            cls_exp = cls_emb.unsqueeze(1).expand_as(vis_tokens)
            x = th.cat([vis_tokens, cls_exp], dim = -1)
        else:
            print("[WARN] CLS tokens are zeroed out.")
            cls_exp = cls_emb.unsqueeze(1).expand_as(vis_tokens)
            x = th.cat([vis_tokens,th.zeros_like(cls_exp)], dim = -1)
        return self.mlp(x).squeeze(-1)
    
    
class RegionFeatureProjector(nn.Module):
    '''
    dec_feat: [B,K, D_det]
    box_feat: [B,K, D_box]
    attr_feat: [B,K,D_attr]
    
    Returns:
    vis_embeds: [B,K,H_vb]
    '''
    def __init__ (self, config):
        super().__init__()
        self.input_dim = config.image_input_dim
        self.hidden_size = config.hidden_size
        self.dropout = config.dropout
        
        self.proj = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, self.hidden_size)
        )

    def forward(self, dec_feat, box_feat=None, attr_feat=None):
        parts = [dec_feat]
        if box_feat is not None:
            parts.append(box_feat)
        if attr_feat is not None:
            parts.append(attr_feat)
        x = th.cat(parts, dim = -1)
        return self.proj(x)


        
        

