import os
from PIL import Image

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except:
        return False

def safe_load_images(image_names, root_dir, resize_to=None):
    """
    Given a list of image filenames, returns a list of valid RGB PIL images.
    - Converts grayscale/CMYK → RGB
    - Substitutes dummy black image for missing/corrupted files
    """
    loaded_images = []
    for name in image_names:
        img_path = os.path.join(root_dir, name)
        try:
            img = Image.open(img_path)
            if img.mode != "RGB":
                img = img.convert("RGB")
            if resize_to:
                img = img.resize(resize_to)
            loaded_images.append(img)
        except Exception as e:
            print(f"[WARN] Could not load {img_path}: {e}")
            dummy = Image.new("RGB", resize_to or (224, 224), (0, 0, 0))
            loaded_images.append(dummy)
    return loaded_images

def get_value(cfg, key):
    if not hasattr(cfg, key):
        return None
    return getattr(cfg, key)