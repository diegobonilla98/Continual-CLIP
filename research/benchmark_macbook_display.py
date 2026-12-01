import json
from pathlib import Path

from PIL import Image, ImageChops, ImageOps
from threadpoolctl import threadpool_limits

from encoder_utils import CHECKPOINTS, encode_images, encode_texts, load_model_and_processor
from research.benchmark_named_product import BETA, CATALOG, DESIGN, MEDIA_ROOT, WEIGHT, reviewed_pool
from research.benchmark_named_product_background_swap import MASKS, foreground_mask
from research.benchmark_named_product_context import SHOTS, TEXT, evaluate_context
from research.cohort_review import canonical_json, digest
from research.validate_cohort import require


PANELS = Path(__file__).with_name("macbook_display_regions.json")
KEYBOARDS = Path(__file__).with_name("macbook_keyboard_regions.json")
OUTPUT = Path(__file__).with_name("macbook_display_results.json")
MATTES = {"dark": (32, 32, 32), "gray": (112, 112, 112)}
BACKGROUND = (150, 150, 150)
SETTINGS = {
    "original": ("original", "original"),
    "dark_gallery": ("original", "dark"),
    "dark_both": ("dark", "dark"),
    "gray_both": ("gray", "gray"),
    "neutral_background": ("neutral", "neutral"),
    "neutral_dark_gallery": ("neutral", "neutral_dark"),
    "neutral_dark_both": ("neutral_dark", "neutral_dark"),
    "neutral_gray_both": ("neutral_gray", "neutral_gray"),
    "neutral_gray_both_grayscale": ("neutral_gray_luma", "neutral_gray_luma"),
    "gray_keyboard_gallery": ("neutral_gray_luma", "keyboard_gray"),
    "gray_keyboard_both": ("keyboard_gray", "keyboard_gray"),
    "dark_keyboard_both": ("keyboard_dark", "keyboard_dark"),
}


def make_views(photo, screen, foreground, keyboard):
    screen_area = screen.histogram()[255]
    keyboard_area = keyboard.histogram()[255]
    require(ImageChops.multiply(screen, foreground).histogram()[255] >= .98 * screen_area,
            "A display panel extends beyond the laptop silhouette")
    require(ImageChops.multiply(keyboard, foreground).histogram()[255] >= .98 * keyboard_area and
            ImageChops.multiply(keyboard, screen).getbbox() is None, "A keyboard overlaps the display or exceeds the silhouette")
    neutral_background = Image.new("RGB", photo.size, BACKGROUND)
    views = {"original": photo, "neutral": Image.composite(photo, neutral_background, foreground)}
    for name, color in MATTES.items():
        views[name] = Image.composite(Image.new("RGB", photo.size, color), photo, screen)
        views[f"neutral_{name}"] = Image.composite(views[name], neutral_background, foreground)
    views["neutral_gray_luma"] = ImageOps.grayscale(views["neutral_gray"]).convert("RGB")
    for name, color in MATTES.items():
        views[f"keyboard_{name}"] = Image.composite(Image.new("RGB", photo.size, color), views["neutral_gray_luma"], keyboard)
    total_area = photo.width * photo.height
    return views, {"display": screen_area / total_area, "keyboard": keyboard_area / total_area}


def prepare():
    design = json.loads(DESIGN.read_bytes())
    inventory = json.loads(CATALOG.read_bytes())
    silhouettes = json.loads(MASKS.read_bytes())
    panels = json.loads(PANELS.read_bytes())
    keyboards = json.loads(KEYBOARDS.read_bytes())
    require(panels["schema"] == 1 and panels["status"] == "development_regions_frozen_before_display_scoring" and
            panels["design_sha256"] == digest(design) and panels["silhouettes_sha256"] == digest(silhouettes) and
            panels["reference_size"] == silhouettes["reference_size"], "The panel source design or silhouettes changed")
    photos, pool = reviewed_pool(design, inventory, MEDIA_ROOT)
    require(keyboards["schema"] == 1 and keyboards["status"] == "exploratory_followup_after_display_scores" and
            keyboards["panels_sha256"] == digest(panels), "The keyboard regions reference a different display design")
    require(panels["photos"].keys() == keyboards["photos"].keys() == photos.keys(), "Every photo needs fixed display and keyboard regions")
    views, area = {}, {}
    for row in design["photos"]:
        key = row["id"]
        panel = panels["photos"][key]
        keyboard = keyboards["photos"][key]
        silhouette = silhouettes["datasets"][DESIGN.name][key]
        photo = photos[key]
        require(panel["sha256"] == keyboard["sha256"] == silhouette["sha256"] == row["sha256"], f"The source bytes changed for {key}")
        masks = (foreground_mask(photo, panel["polygon"], panels["reference_size"]),
                 foreground_mask(photo, silhouette["polygon"], silhouettes["reference_size"]),
                 foreground_mask(photo, keyboard["polygon"], keyboards["reference_size"]))
        views[key], area[key] = make_views(photo, *masks)
    return design, pool, panels, keyboards, views, area


def main():
    design, pool, panels, keyboards, views, area = prepare()
    report = {"schema": 1, "status": "exploratory_development_only", "target": design["target"],
              "panels_sha256": digest(panels), "keyboards_sha256": digest(keyboards), "settings": SETTINGS, "shots": SHOTS, "weight": WEIGHT,
              "beta": BETA, "display_colors": MATTES, "background_color": BACKGROUND,
              "edited_area_by_photo": area, "models": {}}
    for name in CHECKPOINTS:
        model, processor, _ = load_model_and_processor(name, local_files_only=True)
        prompts = dict(zip(TEXT, encode_texts(model, processor, [design["prompts"][key] for key in TEXT]).cpu().numpy()))
        vectors = {view: dict(zip(views, encode_images(model, processor, [photo[view] for photo in views.values()]).cpu().numpy()))
                   for view in dict.fromkeys(view for pair in SETTINGS.values() for view in pair)}
        scores = evaluate_context(pool, vectors, prompts, SETTINGS)
        report["models"][name] = {"embedding_space": model.retrieval_space, **scores}
        print(name, {setting: {policy: round(scores["means"][setting][policy]["ap"], 3)
                               for policy in ("real_name", "detailed", "centroid", "blend")} for setting in SETTINGS}, flush=True)
        del model
    OUTPUT.write_bytes(canonical_json(report))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
