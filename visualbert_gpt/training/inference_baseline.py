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
from utils import get_value, safe_load_images
from dataloaders import Dataloader
from tqdm import tqdm
from torchvision.ops import roi_align
from initializations import init_head_bias_to_prior
import torch.nn.functional as F
import time
import os

class Config:    
    def __init__(self):
        for path in [self.logdir]:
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

    simmc_json_test = "./data/ambiguous_candidates/simmc2.1_ambiguous_candidates_dstc11_devtest.json"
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
    logname = f"test-ablation-baseline-{time.time_ns()//1e6}.log"
    logfile_path = f"{logdir}/{logname}"
    checkpoint = "checkpoints/logs/phase1-A4-grounding1762592005119.0/epoch4-step500/model.pt"
    warmup_ratio = 0.05
    lr_decay = 0.8
    weight_decay = 0.05
    min_lr_ratio = 1e-2

    num_objects = 30
    max_detected_objects= 30
    # ablation_no_vision = True
    # ablation_shuffle_vision = True
    # ablation_no_text = True
    ablation_use_cls = True

cfg = Config()
scene_db = build_scene_db_from_dir(cfg.scene_dir)
detr = DetrResnet50(cfg)
detr.eval()
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vb_cfg = VisualBertConfig.from_pretrained(cfg.vb_model)

cfg.vis_dim = 256 # detr output dimension
vb = VisualBertEncoder(cfg, vb_cfg)
# coref_head = CorefBCEHead(vb_cfg.hidden_size, cfg.num_objects, cfg.dropout,  cfg.device).to(cfg.device)
coref_head = CorefHeadVis(hidden_size=vb_cfg.hidden_size, device = cfg.device, use_cls_skip=get_value(cfg, "ablation_use_cls"), p = cfg.dropout, init_list = [init_head_bias_to_prior])

roi_proj = nn.Linear(256, vb.vis_dim, bias = True).to(cfg.device)

params = list(vb.parameters()) + list(coref_head.parameters()) + list(roi_proj.parameters())

criterion_coref = cfg.criterion_coref

args_dict = {
    'max_length': cfg.max_length,
    'max_turns' : cfg.max_turns,
    'use_gpu' : cfg.use_gpu
}
# train_dataset = Dataloader(tokenizer, None, cfg.simmc_json_train, args_dict, hidden_labels=False)
test_dataset = Dataloader(tokenizer, None, cfg.simmc_json_test, args_dict, hidden_labels  = False)

pos_weight = 1.5
effective_lr = cfg.batch_size / 256 * cfg.lr

min_lr = cfg.lr * 1e-2

optimizer = optim.AdamW(params, lr = effective_lr)

def is_no_decay(n):
    return n.endswith("bias") or "LayerNorm.weight" in n or "layer_norm" in n

best_f1 = 0

if hasattr(cfg, "checkpoint") and cfg.checkpoint is not None:
    print(f"Loading checkpoint {cfg.checkpoint}")
    checkpoint = th.load(cfg.checkpoint, map_location = cfg.device)
    vb.load_state_dict(checkpoint['visualbert'])
    print("Loaded visualbert weights")
    coref_head.load_state_dict(checkpoint['coref_head'])
    print("Loaded coref heads weights")
    
    
def run_evaluation():
    best_f1, dev_f1 = evaluate_model(
        epoch=f"Test Evaluation",
        dev_dataset=test_dataset,
        vb=vb,
        detr=detr,
        optimizer=optimizer,
        coref_head=coref_head,
        dst_heads=None,
        running_pos_rate=0,
        pos_weight=pos_weight,
        cfg=cfg,
        roi_proj=roi_proj,
        best_f1=0,
        train_loss = 0.00
    )

if __name__ == '__main__':
    
    with open(cfg.logfile_path, 'a') as f:
        for k in sorted(dir(cfg)):
            if k.startswith('_'):
                continue
            v = getattr(cfg, k)
            if callable(v):
                continue
            f.write(f"{k}: {v}\n")
        
    run_evaluation()