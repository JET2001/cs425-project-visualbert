from math import ceil
from typing import List
from sklearn.metrics import f1_score, precision_score, recall_score
import torch as th
import torch.nn as nn
from tqdm import tqdm
from typing import Union
from dataloaders import Dataloader
from dataloaders.utils_scene import build_scene_db_from_dir, gt_boxes_in_object_map_order
from detr_feature_extractor.alignment_helper import align_one_image
from visualbert_gpt.models import VisualBertEncoder
from visualbert_gpt.models.heads import CorefHeadVis, CorefCEHead, SlotBCEHead
from detr_feature_extractor import DetrResnet50
from utils import safe_load_images, get_value
from losses import focal_bce
import numpy as np
from torchvision.ops import roi_align
from sklearn.metrics import precision_recall_curve 
import torch.nn.functional as F
from visualbert_gpt.models.cross_attention import VisionCrossAttention
@th.no_grad()
def evaluate_model(
    epoch: str, 
    dev_dataset: Dataloader, 
    vb : VisualBertEncoder, 
    detr: DetrResnet50, 
    optimizer: th.optim,
    coref_head : CorefCEHead , 
    cross_attn: VisionCrossAttention,
    dst_heads : List[Union[CorefCEHead, SlotBCEHead]],
    running_pos_rate: float,
    pos_weight: float,
    roi_proj: nn.Module,
    cfg: object, 
    best_f1: float,
    train_loss: float,
):
    vb.eval()
    coref_head.eval()
    max_len = cfg.max_detected_objects
    # criterion_coref = nn.BCEWithLogitsLoss(pos_weight=th.full((max_len,), pos_weight_val, device=cfg.device ,dtype=th.float32), reduction = 'none')
    # criterion_coref = nn.BCEWithLogitsLoss(reduction='none')
    loss = 0.0
    all_coref_labels = []
    all_coref_probs = []
    all_coref_labels_aligned = []
    all_coref_probs_aligned = []
    all_coref_preds_aligned = []
    num_batches = ceil(dev_dataset.num_instances / cfg.batch_size)
    # thresholds = np.linspace(0.05, 0.5, 10)
    scene_db = build_scene_db_from_dir(cfg.scene_dir)
    
    for batch in dev_dataset.get_entire_batch(cfg.batch_size):
        image = batch['image']
        enc_text = batch['text_in']
        gt_label = batch['gt_label']
        obj_maps = batch['object_map']

        text_ids = enc_text['input_ids'].to(cfg.device)
        text_mask = enc_text["attention_mask"].to(cfg.device)

        # process images
        image_pil = safe_load_images(image, root_dir=cfg.image_dir, resize_to=None)
        dec_feats, query_info, fmap, stride, orig_sizes, resized_hw = detr(image_pil, return_backbone=True)
        fmap= fmap.to(cfg.device)

        # constants
        max_len = cfg.max_detected_objects
        D = dec_feats.size(-1)
        B = len(gt_label)
        _ , Denc , Hf, Wf = fmap.shape
        Hpad = float(Hf * stride)  # padded image height used by the backbone
        Wpad = float(Wf * stride)  # padded image width used by the backbone
        boxes_list_resized = []
        candidate_mask = th.zeros(B, max_len, dtype=th.bool, device=cfg.device)

        for b in range(B):
            bx = gt_boxes_in_object_map_order(image[b], obj_maps[b], scene_db)
            this_boxes = []
            hres, wres = resized_hw[b]
            horig, worig = orig_sizes[b].float()
            sx = wres / max(worig, 1.0)
            sy = hres / max(horig, 1.0)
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
                aligned_feats_backbone[b, candidate_mask[b]] = vecs[idx: idx + num_objects]
            idx += num_objects

        visual_embeds = roi_proj(aligned_feats_backbone)
        if get_value(cfg, "ablation_no_vision"):
            # print("Removing vision")
            visual_embeds = th.zeros_like(visual_embeds)
        
        if get_value(cfg, "ablation_shuffle_vision"):
            print("Shuffle vision")
            perm = th.randperm(visual_embeds.size(1), device = visual_embeds.device)
            visual_embeds = visual_embeds[:, perm, :]
            
        visual_mask = candidate_mask
        assert visual_embeds.shape[-1] == vb.vis_dim, f"{visual_embeds.shape}, {vb.vis_dim}"

        y_coref = th.zeros(B, max_len, device = cfg.device, dtype=th.float32)
        for i, label in enumerate(gt_label):
            L = min(label.numel(), max_len)
            if L > 0:
                y_coref[i, :L] = label[:L].to(cfg.device)

        hidden, fused_mask = vb(
            input_ids=text_ids.to(cfg.device), 
            attention_mask=text_mask.to(cfg.device), 
            visual_embeds=visual_embeds.to(cfg.device), 
            visual_attention_mask=visual_mask.long(), 
        )
        cls = hidden[:, 0, : ]
        visual_tokens = hidden[:, -max_len:, :]
        fused_cls = cross_attn(cls, visual_tokens, visual_mask)
        logits_coref = coref_head(visual_tokens, fused_cls)
        
        used_mask = candidate_mask
        ce = F.binary_cross_entropy_with_logits(logits_coref, y_coref, reduction='none')

        w_pos = 1.0
        w_neg = 1.0
        w = th.where(
            y_coref == 1,
            th.tensor(w_pos, device=ce.device),
            th.tensor(w_neg, device=ce.device)
        )
        loss += (ce * w * used_mask.float()).sum() / (used_mask.sum().clamp_min(1))
        # match the features obtained from DETR with the given bounding boxes from scene

        probs_coref = th.sigmoid(logits_coref)
        all_coref_labels.append(y_coref[candidate_mask].detach().cpu())
        all_coref_probs.append(probs_coref[candidate_mask].detach().cpu())
        preds_coref = (probs_coref >= 0.25).long()
        all_coref_labels_aligned.append(y_coref[used_mask].detach().cpu())
        all_coref_probs_aligned.append(probs_coref[used_mask].detach().cpu())
        all_coref_preds_aligned.append(preds_coref[used_mask].detach().cpu())
        # all_coref_preds.append(preds_coref[visual_mask].detach().cpu())
    loss = loss / max(1, num_batches)  

    if len(all_coref_labels) == 0:
        coref_f1 = 0.0
    else: 
        y_true = th.cat(all_coref_labels).numpy().flatten()
        y_preds = th.cat(all_coref_preds_aligned).numpy().flatten()

        coref_f1 = f1_score(y_true, y_preds)
        precision_fixed = precision_score(y_true, y_preds)
        recall_fixed = recall_score(y_true, y_preds)


        y_probs = th.cat(all_coref_probs).numpy().flatten()
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
        y_true_aln = th.cat(all_coref_labels_aligned).numpy().flatten()
        y_prob_aln = th.cat(all_coref_probs_aligned).numpy().flatten()
        unsafe = False
        if y_true_aln.sum() == 0.0:
            unsafe=True
        precisions_aln, recalls_aln, thresholds_aln = precision_recall_curve(y_true_aln, y_prob_aln)
        coref_f1_best = 0.0
        coref_f1_best, cur_best = 0, 0.0
        precision, recall = 0.0, 0.0

        coref_f1_best_aln, cur_best_aln = 0, 0.0
        precision_aln, recall_aln = 0.0, 0.0

        eps=1e-12
        for (p,r,t) in zip(precisions, recalls, thresholds):
            f1 = 2./((1./(p+eps) + 1./(r+eps)) +eps)
            if f1 > coref_f1_best:
                coref_f1_best = f1
                cur_best = t
                precision = p
                recall = r
        if not unsafe:
            for (p,r,t) in zip(precisions_aln, recalls_aln, thresholds_aln):
                f1 = 2./((1./(p+eps) + 1./(r+eps)) +eps)
                if f1 > coref_f1_best_aln:
                    coref_f1_best_aln = f1
                    cur_best_aln = t
                    precision_aln = p
                    recall_aln = r     

        with open(cfg.logfile_path, 'a') as f:
            if not unsafe:
                s = ' | '.join([f'F1 (aln) {coref_f1_best_aln:.4f}', f'Threshold (aln) {cur_best_aln:.4f}', f'Precision (aln) {precision:.4f}', f'Recall (aln) {recall:.4f}' ])
            else:
                s = 'ALN Eval not used'
            f.write(f"Epoch {epoch} | F1 [Eval] {coref_f1:.4f} Precision [Eval] {precision_fixed:.4f} | Recall [Eval] {recall_fixed:.4f} | Loss {loss:.4f} | F1 {coref_f1_best:.4f} | Threshold {cur_best:.4f} | Precision {precision:.4f} | Recall {recall:.4f} | Train Loss {train_loss:.4f} | {s}\n")

        if hasattr(cfg, "checkpoint_model_path") and coref_f1 > best_f1:
            best_f1 = coref_f1
            th.save({
                "visualbert": vb.state_dict(),
                "coref_head": coref_head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cross_attn":cross_attn.state_dict(),
            }, f"{cfg.checkpoint_model_path}/model.pt")
            with open(f"{cfg.checkpoint_model_path}/metrics.txt", 'w') as f:
                if not unsafe:
                    s = ' | '.join([f'F1 (aln) {coref_f1_best_aln:.4f}', f'Threshold (aln) {cur_best_aln:.4f}', f'Precision (aln) {precision_aln:.4f}', f'Recall (aln) {recall_aln:.4f}' ])
                else:
                    s = 'ALN Eval not used'
                f.write(f"Epoch {epoch} | F1 [Eval] {coref_f1} | Loss {loss:.4f} | F1 {coref_f1:.4f} | Threshold {cur_best:.4f} | Precision {precision_aln:.4f} | Recall {recall_aln:.4f} | Train Loss {train_loss:.4f} | {s}\n")

    return best_f1, coref_f1