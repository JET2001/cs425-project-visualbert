import torch.nn.functional as F
import torch as th
def focal_bce(logits, targets, alpha = 0.25, gamma = 2.0, reduction = 'none'):
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    p = th.sigmoid(logits)
    pt = p * targets + (1-p) * (1-targets)
    w = alpha * targets + (1-alpha) * (1-targets)
    loss = w * (1-pt).pow(gamma) * ce
    if reduction == 'none':
        return loss
    return loss.mean()
    