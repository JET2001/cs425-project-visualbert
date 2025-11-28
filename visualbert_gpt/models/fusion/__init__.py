from .early_fusion import EarlyFusion
from .base_fusion import BaseFusion

def get_fusion_module(fusion_type:str = 'default')->BaseFusion:
    fusion_type = fusion_type.lower()
    if fusion_type == 'default':
        return EarlyFusion()
    else:
        raise NotImplementedError("i am not jesus")
