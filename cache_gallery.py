import encoder_utils
import os
import json
import numpy as np
from PIL import Image
import torch

def cache_gallery_embeddings(
    gallery_dir: str,
    cache_dir: str = r"F:\CLIPInfiniteConcepts\gallery_cache",
    model_name: str = "openai/clip-vit-base-patch32",
    device: str = None,
    batch_size: int = 32
):
    os.makedirs(cache_dir, exist_ok=True)
    
    print(f"Loading model: {model_name}")
    model, processor, _ = encoder_utils.load_model_and_processor(model_name, device=device)
    
    exts = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".JPEG")
    image_paths = [
        os.path.join(gallery_dir, p)
        for p in os.listdir(gallery_dir)
        if os.path.splitext(p)[1].lower() in exts and os.path.isfile(os.path.join(gallery_dir, p))
    ]
    image_paths = sorted(image_paths)
    
    print(f"Found {len(image_paths)} images in gallery")
    
    all_embeddings = []
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i + batch_size]
        print(f"Processing batch {i//batch_size + 1}/{(len(image_paths) + batch_size - 1)//batch_size}")
        
        imgs = [Image.open(p).convert("RGB") for p in batch_paths]
        
        with torch.no_grad():
            embeddings = encoder_utils.encode_images(
                model, processor, imgs, device=device, normalize=True
            ).cpu().numpy()
        
        all_embeddings.append(embeddings)
    
    all_embeddings = np.vstack(all_embeddings)
    
    cache_path = os.path.join(cache_dir, "gallery_embeddings.npz")
    paths_path = os.path.join(cache_dir, "gallery_paths.json")
    
    np.savez_compressed(cache_path, embeddings=all_embeddings)
    
    with open(paths_path, "w", encoding="utf-8") as f:
        json.dump({"paths": image_paths, "model": model_name}, f, indent=2)
    
    print(f"Cached {len(image_paths)} embeddings to {cache_path}")
    print(f"Saved paths to {paths_path}")
    print(f"Embedding shape: {all_embeddings.shape}")

if __name__ == "__main__":
    gallery_dir = r"F:\CLIPInfiniteConcepts\gallery"
    cache_dir = r"F:\CLIPInfiniteConcepts\gallery_cache"
    
    cache_gallery_embeddings(
        gallery_dir=gallery_dir,
        cache_dir=cache_dir,
        model_name="openai/clip-vit-base-patch32",
        device=None,
        batch_size=32
    )

