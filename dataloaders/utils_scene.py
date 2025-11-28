# utils_scene.py
import os, json
from pathlib import Path

def _xywh_to_xyxy(x, y, w, h):
    return [x, y, x + w, y + h]

def normalize_img_key(name: str) -> str:
    stem = Path(name).stem
    if stem.startswith("m_"): stem = stem[2:]
    return stem

def stem_without_suffix(p: Path, suffix: str) -> str:
    s = p.stem
    return s[:-len(suffix)] if s.endswith(suffix) else s

def build_scene_db_from_dir(scene_dir: str):
    """
    Reads every *_scene.json and *_bbox.json in `scene_dir` and returns:
      scene_db[normalized_image_name]['boxes_by_id'][global_object_id] = [x1,y1,x2,y2]
    """
    scene_dir = Path(scene_dir)
    scene_db = {}

    def ensure_entry(img_key):
        if img_key not in scene_db:
            scene_db[img_key] = {"boxes_by_id": {}}
        return scene_db[img_key]["boxes_by_id"]

    for p in scene_dir.glob("*_scene.json"):
        with open(p,'r') as f:
            data = json.load(f)
        scenes = data.get('scenes', data if isinstance(data, list) else [data])
        key = normalize_img_key(stem_without_suffix(p, '_scene'))
        for sc in scenes:
            boxes_by_id = ensure_entry(key)
            for obj in sc.get('objects', []):
                oid = obj.get('index', obj.get('id'))
                if oid is None:
                    continue
                box = obj.get("bbox")
                boxes_by_id[oid] = _xywh_to_xyxy(*box)

    return scene_db

def gt_boxes_in_object_map_order(image_name, object_map, scene_db):
    key = normalize_img_key(image_name)
    assert key in scene_db, f"key = {key}, scene_db keys = {scene_db.keys()}"
    boxes_by_id = scene_db.get(key, {}).get("boxes_by_id")
    assert boxes_by_id, f"[ERROR] No boxes for {key}"
    return [boxes_by_id.get(oid) for oid in object_map]
