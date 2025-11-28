'''
VisualBERT baseline for the disambiguate candidate identification task (SIMMC Task 2.1)
'''
from math import ceil
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

from dataloaders.utils_scene import build_scene_db_from_dir, gt_boxes_in_object_map_order
from detr_feature_extractor.alignment_helper import align_one_image

import torch as th
import torch.nn as nn
import torch.optim as optim
from transformers import VisualBertConfig, AutoTokenizer
from visualbert_gpt.models import VisualBertEncoder
from detr_feature_extractor import DetrResnet50
from visualbert_gpt.models.heads import CorefBCEHead, CorefCEHead, SlotBCEHead, SlotCEHead, RegionFeatureProjector, CorefHeadVis
from visualbert_gpt.training.evaluation_baseline import evaluate_model
from losses import focal_bce
from utils import safe_load_images
from dataloaders import Dataloader
from tqdm import tqdm
from torchvision.ops import roi_align
from initializations import init_head_bias_to_prior
import torch.nn.functional as F
import time
import os
class Config:    
    def __init__(self):
        for path in [self.checkpoint_dir, self.logdir, self.best_model_dir, self.checkpoint_model_path]:
            os.makedirs(path, exist_ok=True)
        
    detr_model_name = "yainage90/fashion-object-detection"
    detr_threshold = 0.5
    detr_trainable = False
    roi_align = True

    device = "cuda" if th.cuda.is_available() else "cpu"
    
    vb_model = "uclanlp/visualbert-vqa-coco-pre"
    fusion_type="default"
    dropout=0.2
    sanity_check=True
    batch_size = 32
    lr = 2.5e-4

    simmc_json_train = "./data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_train.json"
    simmc_json_dev = "./data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_dev.json"
    image_dir = "./data/scene_images_dstc10_public"
    scene_dir = "./data/public"

    max_length = 256
    max_turns = 5
    use_gpu = th.cuda.is_available()

    criterion_coref = nn.BCEWithLogitsLoss(reduction = 'none')
    lambda_dst = 1.0
    skip_dst = True


    num_epoch = 20
    hard_stop_at_step_no = 1001
    val_interval = 100
    logdir = "logs"
    logname = f"phase1-A4-grounding{time.time_ns()//1e6}.log"
    logfile_path = f"{logdir}/{logname}"
    checkpoint_dir = 'checkpoints'
    best_model_dir = f"{checkpoint_dir}/{logfile_path.rstrip('.log')}"
    checkpoint_model_path = f"{best_model_dir}/checkpoint_best"
    # checkpoint = None
    warmup_ratio = 0.05
    lr_decay = 0.8
    weight_decay = 0.05
    min_lr_ratio = 1e-2

    num_objects = 30
    max_detected_objects= 30

cfg = Config()
scene_db = build_scene_db_from_dir(cfg.scene_dir)
detr = DetrResnet50(cfg)
detr.eval()
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vb_cfg = VisualBertConfig.from_pretrained(cfg.vb_model)

cfg.vis_dim = 256 # detr output dimension
vb = VisualBertEncoder(cfg, vb_cfg)
# coref_head = CorefBCEHead(vb_cfg.hidden_size, cfg.num_objects, cfg.dropout,  cfg.device).to(cfg.device)
coref_head = CorefHeadVis(hidden_size=vb_cfg.hidden_size, device = cfg.device, use_cls_skip=True, p = cfg.dropout, init_list = [init_head_bias_to_prior])

roi_proj = nn.Linear(256, vb.vis_dim, bias = True).to(cfg.device)

params = list(vb.parameters()) + list(coref_head.parameters()) + list(roi_proj.parameters())

criterion_coref = cfg.criterion_coref

args_dict = {
    'max_length': cfg.max_length,
    'max_turns' : cfg.max_turns,
    'use_gpu' : cfg.use_gpu
}
train_dataset = Dataloader(tokenizer, None, cfg.simmc_json_train, args_dict, hidden_labels=False)
pos_weight = 1.5
effective_lr = cfg.batch_size / 256 * cfg.lr
min_lr = cfg.lr * 1e-2
optimizer = optim.AdamW(params, lr = effective_lr)
num_batches = max(1, ceil(train_dataset.num_instances / cfg.batch_size))
n_total_steps = num_batches * cfg.num_epoch
# scheduler = optim.lr_scheduler.CosineAnnealingLR(
#     optimizer, 
#     eta_min=min_lr, 
#     T_max= n_total_steps
# )

def is_no_decay(n):
    return n.endswith("bias") or "LayerNorm.weight" in n or "layer_norm" in n

warmup_steps = max(100, int(cfg.warmup_ratio * n_total_steps))
warmup = optim.lr_scheduler.LinearLR(optimizer, start_factor=0.3, end_factor=1.0, total_iters= warmup_steps)

# LLRD --> ie. embeddings have the slowest update, each layer of the encoder has a decayed LR
vb_base = vb.visualbert
layers = list(vb_base.encoder.layer)
L = len(layers)

emb_named = list(vb_base.embeddings.named_parameters())
emb_lr = effective_lr * (cfg.lr_decay **(L+1))
param_groups = []
param_groups += [
    {
        "params": [p for n,p in emb_named if not is_no_decay(n)], "lr": emb_lr, "weight_decay": cfg.weight_decay
    },
    {
        "params": [p for n,p in emb_named if is_no_decay(n)], "lr" : emb_lr, "weight_decay": 0.00
    }
]

for idx, layer in enumerate(reversed(layers)):
    layer_lr = effective_lr * (cfg.lr_decay **(idx))
    named = list(layer.named_parameters())
    param_groups += [
        {
            "params": [p for n,p in named if not is_no_decay(n)], "lr": layer_lr, "weight_decay": cfg.weight_decay
        },
        {
            "params": [p for n,p in named if is_no_decay(n)], "lr" : layer_lr, "weight_decay": 0.00
        }
    ]
head_named = list(coref_head.named_parameters())
param_groups += [
    {
        "params": [p for n,p in head_named if not is_no_decay(n)], "lr": effective_lr, "weight_decay": cfg.weight_decay
    },
    {
        "params": [p for n,p in head_named if is_no_decay(n)], "lr" : emb_lr, "weight_decay": 0.00
    }
]
roi_named = list(roi_proj.named_parameters())
param_groups += [
    {
        "params": [p for n,p in roi_named if not is_no_decay(n)],
        "lr": effective_lr,  # or a tuned multiplier
        "weight_decay": cfg.weight_decay
    },
    {
        "params": [p for n,p in roi_named if is_no_decay(n)],
        "lr": effective_lr,
        "weight_decay": 0.0
    }
]
optimizer = optim.AdamW(
    param_groups,
    betas=(0.9, 0.98),
    eps=1e-8
)
base_lrs = [g["lr"] for g in optimizer.param_groups]
min_lrs = [x*cfg.min_lr_ratio for x in base_lrs]

scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    eta_min=min_lr, 
    T_max= n_total_steps
)

dev_dataset = Dataloader(tokenizer, None, cfg.simmc_json_dev, args_dict, hidden_labels=False)
alpha = 0.95
running_pos_rate = 0.1
steps = 0

best_f1 = 0

if hasattr(cfg, "checkpoint") and cfg.checkpoint is not None:
    print(f"Loading checkpoint {cfg.checkpoint}")
    checkpoint = th.load(cfg.checkpoint, map_location = cfg.device)
    vb.load_state_dict(checkpoint['visualbert'])
    print("Loaded visualbert weights")
    coref_head.load_state_dict(checkpoint['coref_head'])
    print("Loaded coref heads weights")
    
def train_epoch(epoch: str):
    global steps, best_f1, running_pos_rate, alpha
    if hasattr(cfg, "hard_stop_at_step_no"):
        if steps >= cfg.hard_stop_at_step_no:
            print("Maximum steps reached")
            return
    vb.train()
    coref_head.train()

    total_loss = 0.0
    for batch in tqdm(train_dataset.get_entire_batch(cfg.batch_size), total= num_batches,desc = "Training"):
        image = batch['image']
        obj_maps = batch['object_map']
        enc_text = batch['text_in']
        gt_label = batch["gt_label"]

        text_ids = enc_text['input_ids'].to(cfg.device)
        text_mask = enc_text["attention_mask"].to(cfg.device)
        
        # process images and get features
        image_pil = safe_load_images(image, root_dir=cfg.image_dir, resize_to=None)
        with th.no_grad():
            if cfg.roi_align:
                dec_feats, query_info, fmap, stride, orig_sizes, resized_hw = detr(image_pil, return_backbone = True)
                fmap = fmap.to(cfg.device)

            else:
                raise NotImplementedError()

        # constants
        max_len = cfg.max_detected_objects
        D = dec_feats.size(-1)
        B = len(gt_label)
        Denc = fmap.shape[1]

        boxes_list_resized = []
        candidate_mask = th.zeros(B, max_len, dtype=th.bool, device=cfg.device)

        for b in range(B):
            bx = gt_boxes_in_object_map_order(image[b], obj_maps[b], scene_db)
            hres, wres = resized_hw[b]
            horig, worig = orig_sizes[b].float()
            sx = wres / max(worig, 1.0)
            sy = hres / max(horig, 1.0)
            
            this_boxes = []
            for j, box in enumerate(bx[:max_len]):
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                x1 = x1*sx
                x2 = x2*sx
                y1 = y1*sy
                y2 = y2*sy
                
                x1 = max(0.0, min(x1, float(wres-1)))
                x2 = max(0.0, min(x2, float(wres-1)))
                y1 = max(0.0, min(y1, float(hres-1)))
                y2 = max(0.0, min(y2, float(hres-1)))
                
                this_boxes.append([x1, y1, x2,y2])
                candidate_mask[b, j] = True

            if len(this_boxes) == 0:
                boxes_list_resized.append(th.zeros((0, 4), device=cfg.device, dtype=th.float32))
            else:
                boxes_list_resized.append(th.tensor(this_boxes, device=cfg.device, dtype=th.float32))  
            # bx = [t for t in bx if t is not None][:max_len]
            # num_objects = len(bx)
            # if num_objects == 0:
            #     boxes_list_resized.append(th.zeros((0,4), device =cfg.device, dtype = th.float32))
            #     continue
            # boxes_orig = th.tensor(bx,device=cfg.device, dtype=th.float32)
            # horig, worig = orig_sizes[b].float()
            # hres, wres= resized_hw[b]
            # sx= wres / worig; sy = hres / horig
            # boxes_res =boxes_orig.clone()
            # boxes_res[:, [0,2]] *= sx
            # boxes_res[:, [1,3]] *= sy
            # # clip
            # boxes_res[:, [0,2]] = boxes_res[:, [0,2]].clamp(0, wres.item())
            # boxes_res[:, [1,3]] = boxes_res[:, [1,3]].clamp(0, hres.item())
            # boxes_list_resized.append(boxes_res)
            # candidate_mask[b, :num_objects] = True

        pooled = roi_align(
            input=fmap,
            boxes = boxes_list_resized,
            output_size=7,
            spatial_scale = 1.0/float(stride),
            sampling_ratio = -1,
            aligned=True
        )
        vecs = pooled.mean(dim=(2,3))
        aligned_feats_backbone = th.zeros(B, max_len, Denc, device =cfg.device )
        idx = 0
        for b in range(B):
            num_objects = boxes_list_resized[b].shape[0]
            if num_objects > 0:
                aligned_feats_backbone[b, candidate_mask[b] ] = vecs[idx: idx + num_objects] 
            idx += num_objects

        visual_embeds = roi_proj(aligned_feats_backbone)
        visual_mask = candidate_mask
        assert visual_embeds.shape[-1] == vb.vis_dim, f"{visual_embeds.shape}, {vb.vis_dim}"
        # match the features obtained from DETR with the given bounding boxes from scene
        y_coref = th.zeros(B, max_len, device = cfg.device, dtype=th.float32)
        for i, label in enumerate(gt_label):
            L = min(label.numel(), max_len)
            if L > 0:
                y_coref[i, :L] = label[:L].to(cfg.device)
                # candidate_mask[i, :L] = True
        # attn_mask = (visual_mask | candidate_mask).long()
        # attn_mask = candidate_mask
        #     ], dim = 1)        
        hidden, fused_mask = vb(
            input_ids=text_ids.to(cfg.device), 
            attention_mask = text_mask.to(cfg.device), 
            visual_embeds=visual_embeds.to(cfg.device), 
            visual_attention_mask=visual_mask.long(), 
        )
        # print("hidden_shape = ", hidden.shape)
        cls = hidden[:, 0, : ]
        visual_tokens = hidden[:, -max_len:, :]
        # print("cls shape = ", cls.shape)
        # print("vis_shape = ", visual_tokens.shape)

        logits_coref = coref_head(visual_tokens, cls)
        used_mask = candidate_mask
        # criterion_coref = nn.BCEWithLogitsLoss(pos_weight = th.full((max_len,), pos_weight, dtype= th.float32, device=cfg.device), reduction = 'none')
        ce = F.binary_cross_entropy_with_logits(logits_coref, y_coref, reduction='none')

        w_pos = 1.0
        w_neg = 1.0
        w = th.where(
            y_coref == 1,
            th.tensor(w_pos, device=ce.device),
            th.tensor(w_neg, device=ce.device)
        )
        loss = (ce * w * used_mask.float()).sum() / (used_mask.sum().clamp_min(1))
        # loss_mat = criterion_coref(logits_coref, y_coref)
        # loss = (loss_mat * used_mask.float()).sum() / (used_mask.sum().clamp_min(1.0))
        # if used_mask.sum() == 0:
        #     print("\n[WARN] used_mask.sum() is zero. Skipping batch")
        #     continue

        # # class imbalance
        # # pos = (y_coref *used_mask).sum().clamp_min(1.0)
        # # neg = ((1-y_coref)*used_mask).sum().clamp_min(1.0)
        # # print(f"[LOG] pos = {pos.item()}, neg = {neg.item()}")
        # # # w_pos, w_neg = 1.0, 2.0
        # # batch_rate = pos / (pos + neg + 1e-9)
        # # running_pos_rate = alpha * running_pos_rate + (1-alpha) * batch_rate
        # # pos_weight = min((1-running_pos_rate) / running_pos_rate+1e-9, 3.0)
        # loss_mat = focal_bce(logits_coref, y_coref)
        # loss = (loss_mat * used_mask.float()).sum() / (used_mask.sum().clamp_min(1)+1e-10)
        
        # criterion_coref = nn.BCEWithLogitsLoss(reduction = 'none')


        # loss_mat = criterion_coref(logits_coref, y_coref)
        # loss = (loss_mat * used_mask.float()).sum() / (used_mask.sum().clamp_min(1) + 1e-10)
            

        optimizer.zero_grad()
        loss.backward()
        th.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if (steps < warmup_steps):
            warmup.step()
        else:
            scheduler.step()
        # scheduler.step()
        
        if steps % cfg.val_interval == 0:
            best_f1, dev_f1 = evaluate_model(
                epoch=f"Epoch {epoch} Step {steps}",
                dev_dataset=dev_dataset,
                vb=vb,
                detr=detr,
                optimizer=optimizer,
                coref_head=coref_head,
                dst_heads=None,
                running_pos_rate=running_pos_rate,
                pos_weight=pos_weight,
                cfg=cfg,
                roi_proj=roi_proj,
                best_f1=best_f1,
                train_loss = loss.item()
            )
            # if (steps > 0):
            #     plateau.step(dev_f1) 
            vb.train()
            coref_head.train()

        total_loss += loss.item()
        steps += 1

if __name__ == '__main__':
    
    with open(cfg.logfile_path, 'a') as f:
        for k in sorted(vars(cfg)):
            f.write(f"{k}: {getattr(cfg, k)}\n")
    for epoch in tqdm(range(cfg.num_epoch), desc= "Phase A - Grounding"):
        train_epoch(epoch+1)