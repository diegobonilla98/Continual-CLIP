import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw

from research.build_named_product_review import write_prepared_record
from research.cohort_review import canonical_json, digest, file_sha256, safe_media_path
from research.validate_cohort import require


DESIGN = Path("data/prospective_pico_2/design.json")
MEDIA = Path("D:/hf/prospective_pico_2_media")
REGIONS = Path(__file__).with_name("pico_2_print_regions.json")
OUTPUT = Path("D:/hf/prospective_pico_2_print_control")


def masks_for(photo, region):
    width, height = photo.size
    points = region["generation_polygon"]
    dx, dy = region["sham_offset"]
    sham = [(x + dx, y + dy) for x, y in points]
    masks = []
    for polygon in (points, sham):
        require(len(polygon) >= 3 and all(0 <= x < width and 0 <= y < height for x, y in polygon),
                "A print mask leaves its source image")
        mask = Image.new("L", photo.size)
        ImageDraw.Draw(mask).polygon([tuple(point) for point in polygon], fill=255)
        masks.append(mask)
    target, sham = masks
    area = target.histogram()[255]
    require(0 < area == sham.histogram()[255] and area < width * height, "The print masks need equal, nonzero areas")
    require(ImageChops.multiply(target, sham).getbbox() is None, "A sham mask covers the generation mark")
    return target, sham


def make_views(photo, region):
    target, sham = masks_for(photo, region)
    color = tuple(int(value) for value in np.median(np.asarray(photo)[np.asarray(sham) > 0], axis=0))
    fill = Image.new("RGB", photo.size, color)
    views = {}
    for name, mask in (("generation_print_masked", target), ("sham_masked", sham)):
        view = Image.composite(fill, photo, mask)
        difference = ImageChops.difference(view, photo)
        require(difference.getbbox() is not None, f"{name} produced no image change")
        require(Image.composite(difference, Image.new("RGB", photo.size), ImageChops.invert(mask)).getbbox() is None,
                f"{name} changed pixels outside its mask")
        views[name] = view
    return views, target.histogram()[255]


def render(design, media, specification, output):
    require(specification["schema"] == 1 and specification["design_sha256"] == digest(design),
            "The print masks require the frozen Pico 2 photo design")
    regions = specification["regions"]
    assets = design["support"] + design["gallery"]
    require(regions.keys() == {row["id"] for row in assets}, "Every enrollment and gallery photo needs one region")
    records = {}
    for row in assets:
        key = row["id"]
        source = safe_media_path(media, row["path"])
        region = regions[key]
        require(region["sha256"] == row["sha256"] == file_sha256(source), f"The source bytes changed for {key}")
        with Image.open(source) as source_image:
            photo = source_image.convert("RGB")
            views, area = make_views(photo, region)
        variants = {}
        for name, view in views.items():
            path = Path(name) / f"{key}.png"
            destination = output / path
            buffer = io.BytesIO()
            view.save(buffer, format="PNG")
            write_prepared_record(destination, buffer.getvalue())
            variants[name] = {"path": path.as_posix(), "sha256": file_sha256(destination)}
        records[key] = {"source_sha256": row["sha256"], "mask_pixels": area, "size": list(photo.size), "views": variants}
    receipt = {"schema": 1, "design_sha256": digest(design), "regions_sha256": digest(specification), "photos": records}
    write_prepared_record(output / "receipt.json", canonical_json(receipt))
    return receipt


def main():
    design = json.loads(DESIGN.read_bytes())
    specification = json.loads(REGIONS.read_bytes())
    receipt = render(design, MEDIA, specification, OUTPUT / digest(specification))
    print(f"{len(receipt['photos'])} photos with matched generation-print and sham masks")


if __name__ == "__main__":
    main()
