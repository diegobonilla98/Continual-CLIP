import json
from pathlib import Path

from encoder_utils import CLIP, embedding_space, load_model_and_processor
from retrieval import IMAGE_EXTENSIONS, index_images, save_gallery


GALLERY_DIR = Path("gallery")
CACHE_PATH = Path("data/gallery.npz")
MODEL_NAME = CLIP
GROUPS_PATH = None


def cache_gallery_embeddings(gallery_dir, cache_path, model_name=CLIP, device=None, batch_size=16, groups=None):
    root = Path(gallery_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Gallery folder does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError(f"No supported images in {root}")
    model, processor, _ = load_model_and_processor(model_name, device)
    assets, vectors = index_images(paths, model, processor, groups, batch_size)
    save_gallery(cache_path, embedding_space(model_name), assets, vectors, relative_paths=True)
    return len(assets)


def main():
    groups = json.loads(Path(GROUPS_PATH).read_text(encoding="utf-8")) if GROUPS_PATH else None
    count = cache_gallery_embeddings(GALLERY_DIR, CACHE_PATH, MODEL_NAME, groups=groups)
    print(f"Indexed {count} unique images in {CACHE_PATH}")


if __name__ == "__main__":
    main()
