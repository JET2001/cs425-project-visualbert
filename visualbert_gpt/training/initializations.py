import math
import torch as th

def init_head_bias_to_prior(head, prior=0.25):
    # logit(p) = log(p/(1-p))
    b = math.log(prior / max(1e-12, 1.0 - prior))
    with th.no_grad():
        for n, p in head.named_parameters():
            if n.endswith("bias"):   # works for Linear(..., out_features=1) broadcasted over tokens
                p.fill_(b)