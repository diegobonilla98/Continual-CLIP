import unittest

import numpy as np

from research.benchmark_named_product_composition import average_precision, category_preserving_rotations, projected_scores
from research.benchmark_named_product_signed import direction_scores, perpendicular, solve_cone
from research.benchmark_prospective import relevance_metrics


class NamedProductCompositionTests(unittest.TestCase):
    def test_rotation_preserves_gram_and_category_evidence(self):
        directions = np.array([[1., 0.5], [1., 0.], [0., 2.], [1., 1.]])
        coarse = np.array([1., 0., 0., 0.])
        rotated = category_preserving_rotations(directions, coarse, count=8)
        for sample in rotated:
            np.testing.assert_allclose(sample.T @ sample, directions.T @ directions, atol=1.e-12)
            np.testing.assert_allclose(coarse @ sample, coarse @ directions, atol=1.e-12)
        self.assertGreater(np.linalg.norm(rotated[0] - rotated[1]), 0.5)
        np.testing.assert_array_equal(rotated, category_preserving_rotations(directions, coarse, count=8))

    def test_projection_and_average_precision_follow_existing_scoring(self):
        gallery = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        centroids = np.array([[0.6, 0., 0.8], [0., 1., 0.]])
        axes = np.array([[[1.], [0.], [0.]]])
        fallback = np.array([0.1, 0.3, 0.2])
        scores, energy = projected_scores(gallery, centroids, axes, fallback)
        np.testing.assert_allclose(scores[0], [gallery[:, 0], fallback])
        np.testing.assert_allclose(energy[0], [0.36, 0.])
        grades = np.array([0, 3, 0])
        expected = [relevance_metrics(row, grades)["ap"] for row in scores[0]]
        np.testing.assert_allclose(average_precision(scores, grades >= 2), [expected])

    def test_signed_fit_uses_feasible_faces_and_keeps_semantic_direction(self):
        atoms = np.array([[1., 1.], [0., 1.], [0., 0.]])
        support = np.array([[0., 1., 0.], [1., .5, 0.], [-1., -2., 0.]])
        reconstructed = solve_cone(atoms, support)
        np.testing.assert_allclose(reconstructed, [[.5, .5, 0.], [1., .5, 0.], [0., 0., 0.]])
        reversed_fit = solve_cone(-atoms, support)
        np.testing.assert_allclose(reversed_fit[0], [0., 0., 0.])
        scores, active = direction_scores(np.eye(3), reconstructed, np.array([.1, .2, .3]))
        np.testing.assert_array_equal(active, [True, True, False])
        np.testing.assert_allclose(scores[2], [.1, .2, .3])
        category = np.array([0., 1., 0.])
        np.testing.assert_allclose(perpendicular(support, category) @ category, 0.)


if __name__ == "__main__":
    unittest.main()
