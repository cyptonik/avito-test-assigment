import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from text_experiment_features import append_score_features


class TextExperimentTests(unittest.TestCase):
    def test_ties_and_independent_searches(self):
        result = append_score_features(np.array([2., 2., 4., -3.]), np.array([3, 1]))
        np.testing.assert_allclose(result[:, 1], [.25, .25, 1., 0.])
        np.testing.assert_allclose(result[:, 2], [2., 2., 0., 0.])

    def test_bad_alignment_rejected(self):
        with self.assertRaises(ValueError):
            append_score_features([1., 2.], [1])
        with self.assertRaises(ValueError):
            append_score_features([float('nan')], [1])
