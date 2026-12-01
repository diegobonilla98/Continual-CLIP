import unittest

import numpy as np
from PIL import Image, ImageOps

from research.benchmark_named_product_background_swap import COLORS, foreground_mask, gallery_vectors, make_views, strict_reversals


class BackgroundSwapTests(unittest.TestCase):
    def test_mattes_preserve_foreground_at_original_coordinates(self):
        original = np.arange(120, dtype=np.uint8).reshape(5, 8, 3)
        photo = Image.fromarray(original)
        outline = [(1, 1), (3, 1), (3, 3), (1, 3)]
        mask = np.asarray(foreground_mask(photo, outline, (4, 5))) == 255
        views = make_views(photo, outline, (4, 5))
        self.assertEqual(ImageOps.grayscale(views["warm"]).getpixel((0, 0)),
                         ImageOps.grayscale(views["cool"]).getpixel((0, 0)))
        self.assertEqual(int(mask.sum()), 15)
        for variant, color in COLORS.items():
            self.assertEqual(views[variant].size, photo.size)
            pixels = np.asarray(views[variant])
            np.testing.assert_array_equal(pixels[mask], original[mask])
            self.assertTrue(np.all(pixels[~mask] == color))

    def test_swap_changes_assignment_without_reordering_items(self):
        candidates = ["control", "target", "other-control"]
        grades = np.array([0, 3, 0])
        views = {"warm": {item: [score] for item, score in zip(candidates, (3, 4, 0))},
                 "cool": {item: [score] for item, score in zip(candidates, (4, 2, 2))}}
        warm_target = gallery_vectors(candidates, grades, views, ("warm", "cool")).ravel()
        cool_target = gallery_vectors(candidates, grades, views, ("cool", "warm")).ravel()
        np.testing.assert_array_equal(warm_target, [4, 4, 2])
        np.testing.assert_array_equal(cool_target, [3, 2, 0])
        self.assertEqual(strict_reversals(warm_target, cool_target, grades), 0)
        self.assertEqual(strict_reversals(np.array([1, 4, 2]), cool_target, grades), 0.5)


if __name__ == "__main__":
    unittest.main()
