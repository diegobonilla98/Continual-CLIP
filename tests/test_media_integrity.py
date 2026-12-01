import shutil
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from retrieval import Asset, asset_id, load_gallery, open_image, open_indexed_image, save_gallery


class MediaIntegrityTests(unittest.TestCase):
    def test_move_index_with_media_and_detect_replaced_preview(self):
        space = {"dimension": 2, "model": "fixture"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            image = source / "image.png"
            Image.new("RGB", (4, 4), "red").save(image)
            asset = Asset(asset_id(open_image(image)), "capture", str(image))
            save_gallery(source / "index.npz", space, [asset], [[1, 0]], relative_paths=True)
            moved = root / "moved"
            shutil.move(source, moved)
            row, = load_gallery(moved / "index.npz", space).assets
            self.assertEqual(Path(row.path), moved / "image.png")
            self.assertEqual(open_indexed_image(row).getpixel((0, 0)), (255, 0, 0))
            Image.new("RGB", (4, 4), "blue").save(row.path)
            with self.assertRaisesRegex(ValueError, "changed since indexing"):
                open_indexed_image(row)
