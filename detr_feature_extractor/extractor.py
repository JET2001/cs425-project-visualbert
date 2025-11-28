import math
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection
import torch as th
import torch.nn as nn

def _cxcywh_to_xyxy(cx,cy,w,h):
    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h
    return th.stack([x1,y1,x2,y2], dim = -1)


def factorize_nearest_two_divisors(x : int):
    for it in range(math.floor(math.sqrt(x)), 0, -1):
        if (x % it == 0):
            return it, x//it
class DetrResnet50(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.detr_model_name = config.detr_model_name
        self.device = th.device(config.device)

        self.proc = AutoImageProcessor.from_pretrained(self.detr_model_name)
        self.model = AutoModelForObjectDetection.from_pretrained(self.detr_model_name).to(self.device)
        self.detr_threshold = config.detr_threshold
        # self.model.eval()
        if not config.detr_trainable:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()
        self.backbone_stride = 32

    def forward(self, images, return_backbone: bool = False):
        inputs= self.proc(images=images, return_tensors='pt')
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs, output_hidden_states=True)
        target_sizes = th.tensor([(img.size[1], img.size[0]) for img in images], device = self.device, dtype = th.long)
        H, W = target_sizes[:,0:1], target_sizes[:,1:2]
        logits = outputs.logits
        pred_boxes = outputs.pred_boxes
        probs = logits.softmax(-1)[..., :-1]
        scores, labels = probs.max(-1)

        cxcywh = pred_boxes
        cx = cxcywh[..., 0]*W
        cy = cxcywh[..., 1]*H
        bw = cxcywh[..., 2]*W
        bh = cxcywh[..., 3]*H
        boxes_xyxy = _cxcywh_to_xyxy(cx,cy,bw,bh)

        query_info = []
        B,Q = scores.shape

        for b in range(B):
            keep = scores[b] > self.detr_threshold
            idxs = th.arange(Q, device=self.device)[keep]
            info_b = []
            for q in idxs.tolist():
                info_b.append({
                    'q_idx': q,
                    'score': float(scores[b,q].item()),
                    'label': int(labels[b,q].item()),
                    'box': boxes_xyxy[b,q].tolist()
                })
            query_info.append(info_b)

        decoder_feats = outputs.decoder_hidden_states[-1].detach()
        if not return_backbone:
            return  decoder_feats, query_info

        mem = outputs.encoder_last_hidden_state
        B_, L, D = mem.shape
        Hres, Wres = inputs['pixel_values'].shape[-2:]
        Hf, Wf = factorize_nearest_two_divisors(L)
        # ratio = Wres / float(Hres)
        # Wf = int(math.floor(math.sqrt(L*ratio)))
        # Hf = max(1, L// max(Wf, 1))
        # if Wf * Hf != L:
        #     Hf = int(round(L/Wf))
        
        # Hf = Hres // self.backbone_stride
        # Wf = Wres // self.backbone_stride
        assert Hf*Wf == L, f"Shape mismatch: L={L}, Hf={Hf}, Wf={Wf}. Adjust stride or compute Hf/Wf differently."
        fmap = mem.transpose(1,2).contiguous().view(B_, D, Hf, Wf)
        resized_hw = th.tensor([[Hres, Wres]] * B_, device= self.device, dtype=th.float32)

        return decoder_feats, query_info, fmap, self.backbone_stride, target_sizes, resized_hw
    