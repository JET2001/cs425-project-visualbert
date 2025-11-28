# alignment_helpers.py
import torch as th

def box_iou_xyxy(a, b):
    """
    a: [Na,4]  b: [Nb,4]  → IoU [Na,Nb]
    """
    if a.numel() == 0 or b.numel() == 0:
        return th.zeros((a.shape[0], b.shape[0]), device=a.device)
    area = lambda x: (x[:, 2] - x[:, 0]).clamp_min(0) * (x[:, 3] - x[:, 1]).clamp_min(0)
    A, B = area(a), area(b)
    lt = th.max(a[:, None, :2], b[:, :2])      # [Na,Nb,2]
    rb = th.min(a[:, None, 2:], b[:, 2:])      # [Na,Nb,2]
    wh = (rb - lt).clamp_min(0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = A[:, None] + B[None, :] - inter
    return inter / (union + 1e-9)

def align_one_image(dec_feats_b, query_info_b, gt_boxes_b, max_len, iou_thr=0.5, device="cuda"):
    """
    dec_feats_b: [Q, D]
    query_info_b: list of {q_idx, score, label, box}
    gt_boxes_b: list length L (object_map length), each None or [x1,y1,x2,y2]
    returns:
      aligned_feats [max_len,D] in object_map order
      visual_mask  [max_len] True where a query was matched to that object
    """
    D = dec_feats_b.size(-1)
    L = min(len(gt_boxes_b), max_len)
    aligned = th.zeros(max_len, D, device=device)
    mask = th.zeros(max_len, dtype=th.bool, device=device)

    if len(query_info_b) == 0 or L == 0:
        return aligned, mask

    q_idxs = th.tensor([q["q_idx"] for q in query_info_b], device=device, dtype=th.long)
    q_boxes = th.tensor([q["box"] for q in query_info_b], device=device, dtype=th.float32)

    valid_idx = [i for i, bx in enumerate(gt_boxes_b[:L]) if bx is not None]
    if len(valid_idx) == 0:
        return aligned, mask

    gt = th.tensor([gt_boxes_b[i] for i in valid_idx], device=device, dtype=th.float32)
    ious = box_iou_xyxy(gt, q_boxes)  # [Nv, Nq]
    best_q = ious.argmax(dim=1)       # [Nv]
    best_iou = ious.gather(1, best_q[:, None]).squeeze(1)

    # map back to object_map positions
    for pos_in_valid, obj_pos in enumerate(valid_idx):
        if best_iou[pos_in_valid] >= iou_thr:
            q = q_idxs[best_q[pos_in_valid]].item()
            aligned[obj_pos] = dec_feats_b[q]
            mask[obj_pos] = True

    return aligned, mask