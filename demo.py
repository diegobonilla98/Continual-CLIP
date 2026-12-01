import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from encoder_utils import CLIP, embedding_space, load_model_and_processor
from retrieval import ConceptStore, index_images, save_gallery


ROOT = Path(".artifacts/demo")
MODEL = CLIP
NAME = "Aster 42"
DESCRIPTION = "a small handheld film camera"
SIZE = 288
PRODUCTS = {
    "aster": ((222, 130, 59), (36, 44, 49), 1),
    "lumen": ((50, 133, 171), (26, 35, 44), 2),
    "visor": ((137, 108, 157), (33, 37, 45), 0),
}


def illustration(design, seed):
    rng = random.Random(seed)
    background = rng.choice([(215, 216, 205), (205, 178, 165), (190, 209, 218), (152, 165, 155)])
    base = Image.new("RGB", (SIZE, SIZE))
    noise = [rng.randrange(-9, 10) for _ in range(SIZE * SIZE)]
    base.putdata([tuple(max(0, min(255, v + n - i // 10000)) for v in background) for i, n in enumerate(noise)])
    shadow = Image.new("RGBA", base.size)
    ImageDraw.Draw(shadow).ellipse((34, 178, 263, 232), fill=(18, 19, 28, 140))
    base = Image.alpha_composite(base.convert("RGBA"), shadow.filter(ImageFilter.GaussianBlur(12)))
    body, dark, lenses = PRODUCTS[design]
    device = Image.new("RGBA", base.size)
    draw = ImageDraw.Draw(device)
    draw.rounded_rectangle((47, 83, 242, 210), radius=20, fill=(*body, 255), outline=(*dark, 255), width=4)
    draw.rounded_rectangle((53, 117, 237, 191), radius=11, fill=(*dark, 255))
    draw.rounded_rectangle((72, 73, 118, 89), radius=3, fill=(*dark, 255))
    draw.rounded_rectangle((185, 92, 224, 110), radius=4, fill=(230, 239, 234, 255))
    for i in range(lenses):
        x = 130 + (i * 64 if lenses == 2 else 13)
        ratio = math.ceil(35 / lenses)
        draw.ellipse((x - ratio, 152 - ratio, x + ratio, 152 + ratio), fill=(179, 185, 193, 255))
        draw.ellipse((x - ratio + 3, 155 - ratio, x + ratio - 3, 149 + ratio), fill=(17, 26, 39, 255))
        draw.ellipse((x - 6, 143, x + 7, 151), fill=(103, 161, 179, 255))
    if not lenses:
        draw.rounded_rectangle((91, 135, 195, 176), radius=10, fill=(134, 180, 203, 255))
    device = device.rotate(rng.uniform(-22, 22), resample=Image.Resampling.BICUBIC)
    base.alpha_composite(device, dest=(rng.randrange(-13, 14), rng.randrange(-18, 12)))
    return base.convert("RGB")


def write_sample(root):
    root = Path(root)
    gallery = root / "gallery"
    support = root / "support"
    gallery.mkdir(parents=True, exist_ok=True)
    support.mkdir(parents=True, exist_ok=True)
    for i, design in enumerate(PRODUCTS):
        for shot in range(6):
            illustration(design, 100 + i * 31 + shot).save(gallery / f"{design}-{shot + 1:02}.png")
    for shot in range(3):
        illustration("aster", 991 + shot).save(support / f"reference-{shot + 1:02}.png")
    return sorted(gallery.glob("*.png")), sorted(support.glob("*.png"))


def main():
    gallery, supports = write_sample(ROOT)
    model, processor, _ = load_model_and_processor(MODEL)
    space = embedding_space(MODEL)
    assets, vectors = index_images(gallery, model, processor)
    save_gallery(ROOT / "gallery.npz", space, assets, vectors, relative_paths=True)
    assets, vectors = index_images(supports, model, processor)
    ConceptStore(ROOT / "concepts.sqlite", space).register(NAME, ("aster prototype",), DESCRIPTION, assets, vectors)
    print(f"Built {len(gallery)} gallery images and enrolled {len(supports)} independent demo renders.")
    print(f"Gallery index: {ROOT / 'gallery.npz'}")
    print(f"Concept database: {ROOT / 'concepts.sqlite'}")
    print(f"Search for: a photo of an {NAME}")


if __name__ == "__main__":
    main()
