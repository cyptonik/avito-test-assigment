import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from text_experiment_features import append_score_features, inner_day_splits
from predict_text_candidate import normalize_by_search


class TextExperimentTests(unittest.TestCase):
    def test_ties_and_independent_searches(self):
        result = append_score_features(np.array([2., 2., 4., -3.]), np.array([3, 1]))
        np.testing.assert_allclose(result[:, 1], [.25, .25, 1., 0.])
        np.testing.assert_allclose(result[:, 2], [2., 2., 0., 0.])

    def test_nested_folds_exclude_outer_labels_everywhere(self):
        days = np.repeat(np.arange(5), 3)
        for outer in (3, 4):
            covered = np.zeros(len(days), int)
            for held, fit, score in inner_day_splits(days, outer):
                self.assertFalse((fit & score).any())
                self.assertTrue((days[fit] < outer).all())
                self.assertTrue((days[score] == held).all())
                covered += score
            np.testing.assert_array_equal(covered, (days <= outer).astype(int))

    def test_bad_alignment_rejected(self):
        with self.assertRaises(ValueError):
            append_score_features([1., 2.], [1])
        with self.assertRaises(ValueError):
            append_score_features([float('nan')], [1])

    def test_blending_handles_constant_searches(self):
        result = normalize_by_search([2., 2., 3., 7.], [2, 2])
        np.testing.assert_allclose(result, [0., 0., -1., 1.])
        shifted_scaled = normalize_by_search([20., 20., 30., 70.], [2, 2])
        np.testing.assert_allclose(result, shifted_scaled)
