import torch as th
import torch.nn as nn

class PrefixMapper(nn.Module):
    '''
    Map a visualbert CLS token / pooled region features into P soft-prefix tokens in a GPT embedding space

    Inputs
    visual_bert_rep : [B,H_vb] (CLS token for eg)
    
    Outputs
    prefix_embeds: [B,P,H_gpt]
    ''' 
    def __init__(self, in_dim: int, out_dim: int, num_prefix_tokens : int = 10, dropout: float = 0.1):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.dropout= dropout
        self.num_prefix_tokens = num_prefix_tokens
        self.proj = nn.Sequential(
            nn.Linear(self.in_dim, self.out_dim * self.num_prefix_tokens),
            nn.Tanh(),
            nn.Dropout(self.dropout)
        )
    
    def forward(self, vb_repr):
        B = vb_repr.size(0)
        x = self.proj(vb_repr)
        return x.view(B, self.P, -1)

class PrefixPooler(nn.Module):
    '''
    Optional: pool multiple VB tokens (Eg. mean over region tokens) before mapping
    '''
    def __init__(self, method: str = 'cls'):
        super().__init__()
        assert method in {"cls", "mean"}, "method must be 'cls' or 'mean'"
        self.method = method
    def forward(self, vb_hidden, text_len = None, attn_mask = None):
        if self.method == 'cls':
            return vb_hidden[:, 0]
        if text_len is not None:
            vis_tokens = vb_hidden[:, text_len:]
            return vis_tokens.mean(dim = 1)
        return vb_hidden.mean(dim = 1)
