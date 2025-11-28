import argparse
import json
import os
import torch, torchvision
from torchvision.ops import roi_align
from torchvision.transforms.functional import resize, to_tensor, normalize

from PIL import Image
import numpy as np
from tqdm import tqdm

backbone = torchvision.models.resnet50(weights="IMAGENET1K_V1")
modules = list(backbone.children())[:-2]
body= torch.nn.Sequential(*modules).eval()
proj = torch.nn.Linear(2048, 512, bias=False)
generator = torch.random.manual_seed(42)
torch.nn.init.xavier_uniform_(proj.weight, generator=generator)

@torch.no_grad()
def get_featmap(img_pil):
    img = to_tensor(img_pil)
    img = normalize(
        resize(img, [224,224]), 
        [0.485, 0.456, 0.406], 
        [0.229,0.224,0.225]
    ).unsqueeze(0)
    with torch.no_grad():
        fmap = body(img)
    return fmap, (224,224)

@torch.no_grad()
def roi_to_vec(fmap, boxes_xyxy_resized, img_wh_resized=(224,224), fmap_size=(7,7)):
    if not boxes_xyxy_resized:
        return torch.empty((0, 2048), dtype=fmap.dtype, device=fmap.device)
    rois = torch.tensor([[0, *b] for b in boxes_xyxy_resized], dtype=torch.float32)
    img_w, img_h = img_wh_resized
    hf, wf = fmap.shape[-2], fmap.shape[-1]
    spatial_scale = float(wf) / float(img_w)
    pooled = roi_align(fmap, rois, output_size=fmap_size, spatial_scale = spatial_scale, aligned = True)
    vec = pooled.mean(dim=(2,3))
    return vec

@torch.no_grad()
def make_516d(vec_2048, boxes_xyxy, img_wh_resized=(224, 224)):
    w, h = img_wh_resized
    norm = torch.tensor(
        [[x1/w, y1/h, x2/w, y2/h] for x1,y1,x2,y2 in boxes_xyxy], dtype=torch.float32
    )
    vis512 = proj(vec_2048)
    return torch.cat([vis512, norm], dim = 1)

def load_scene_image_and_boxes(scene_label, scene_json_folder, images_root):
    """
    Returns: image_path (str), image_size (W,H), boxes_xyxy (List[List[float]])
    """
    scene_json_path = os.path.join(scene_json_folder, f"{scene_label}_scene.json")
    bbox_json_path = os.path.join(scene_json_folder, f"{scene_label}_bbox.json")
    with open(scene_json_path, "r") as f:
        scene = json.load(f)

    # Objects list
    objects = scene["scenes"][0]["objects"]

    # SIMMC image filename rule your code uses:
    image_label = scene_label.replace("m_", "")  # match your get_image_name()
    image_name = f"{image_label}.png"
    image_path = os.path.join(images_root, image_name)

    # Load image to know width/height (after load we will still resize to 224 for ResNet)
    with Image.open(image_path) as im:
        W, H = im.size
    if os.path.exists(bbox_json_path):
        with open(bbox_json_path, "r") as f:
            bb = json.load(f)

        # Extract bboxes; try common formats → pixel coords
        boxes_xyxy = []
        items = bb.get("Items", [])
        for it in items:
            b = it.get("bbox", None)
            if not (isinstance(b, (list, tuple)) and len(b) == 4):
                continue
            x,y,w,h = map(float, b)
            x1, y1 = x,y
            x2,y2 = x+w, y+h

            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(W), x2), min(float(H), y2)
            if (x2> x1 and y2 > y1):
                boxes_xyxy.append([x1,y1,x2,y2])
    else:
        boxes_xyxy = [] 
        for obj in objects:
            if "bbox" in obj and isinstance(obj["bbox"], (list,tuple)) and len(obj["bbox"]) == 4:
                # already [x1, y1, x2, y2] in pixels
                x, y, w, h = map(float, obj["bbox"])
                x1, y1 = float(x), float(y)
                x2, y2 = float(x + w), float(y + h)
                # clamp to image bounds just in case
                x1, y1 = max(0.0, x1), max(0.0, y1)
                x2, y2 = min(float(W), x2), min(float(H), y2)
                
            else:
                print(f"No boxes detected - Image path: {image_path}")
                # Fallback if only center/size appear
                cx, cy = obj.get("center", {}).get("x", 0), obj.get("center", {}).get("y", 0)
                w,  h  = obj.get("size", {}).get("w", 0), obj.get("size", {}).get("h", 0)
                x1, y1 = float(cx - w/2), float(cy - h/2)
                x2, y2 = float(cx + w/2), float(cy + h/2)

            if x2 > x1 and y2 > y1:
                boxes_xyxy.append([x1, y1, x2, y2])

    return image_path, (W, H), boxes_xyxy, image_name

@torch.no_grad()
def extract_scene_features(scene_label, scene_json_folder, images_root):
    image_path, (W,H), boxes_xyxy, image_name = load_scene_image_and_boxes(
        scene_label, scene_json_folder, images_root
    )
    if len(boxes_xyxy) == 0:
        # No objects; return empty tensor (the loader in your repo handles empty/misaligned scenes)
        return image_name, torch.zeros((0, 516), dtype=torch.float32)
    
    # 1) Open image
    try:
        im = Image.open(image_path).convert("RGB") 
        # 2) Scale original boxes to the 224x224 space we feed to the backbone
        boxes_resized = []
        for x1,y1,x2,y2 in boxes_xyxy:
            xr1 = x1 * 224.0 / W
            yr1 = y1 * 224.0 / H
            xr2 = x2 * 224.0 / W
            yr2 = y2 * 224.0 / H
            boxes_resized.append([xr1, yr1, xr2, yr2])

        # 3) Feature map from the resized image
        fmap, img_wh_resized = get_featmap(im)               # 224x224

        # 4) ROIAlign → 2048-d vectors
        vec_2048 = roi_to_vec(fmap, boxes_resized, img_wh_resized)

        # 5) Project + append 4-d bbox → 516-d
        feat_516 = make_516d(vec_2048, boxes_resized, img_wh_resized)  # [N,516]
        return image_name, feat_516
    except OSError as e:
        print(e)
        print("image_path = ", image_path)
        # raise OSError
        return image_name, torch.zeros((0, 516), dtype=torch.float32)

def discover_scene_labels(scene_json_folder):
    labels = []
    for fn in os.listdir(scene_json_folder):
        if fn.endswith("_scene.json"):
            labels.append(fn[:-11])  # strip "_scene.json"
    labels.sort()
    return labels

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene_json_folder", required=True)
    ap.add_argument("--images_root", required=True)
    ap.add_argument("--output_pt", required=True)
    ap.add_argument("--scenes_list_json", default=None)
    args = ap.parse_args()
    list_of_scene_labels = None
    if args.scenes_list_json:
        with open(args.scenes_list_json, "r") as f:
            list_of_scene_labels = json.load(f)
    else:
        list_of_scene_labels = discover_scene_labels(args.scene_json_folder)
    all_features = {}
    for scene_label in tqdm(list_of_scene_labels, total = len(list_of_scene_labels), desc = "Generating scene label embeddings"):
        image_name, feat_516 = extract_scene_features(scene_label, args.scene_json_folder, args.images_root)
        all_features[image_name] = feat_516.cpu()
    torch.save(all_features, args.output_pt)


if __name__ == '__main__':
    main()