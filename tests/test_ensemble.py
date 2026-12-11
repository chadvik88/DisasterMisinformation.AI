import unittest

from ensemble import ensemble_with_gnn


class EnsembleTests(unittest.TestCase):
    def test_missing_image_and_graph_do_not_vote_real(self):
        label, score = ensemble_with_gnn("fake", 0.9, None, None, None)
        self.assertEqual(label, "fake")
        self.assertLess(score, 0.5)

    def test_confident_real_text_stays_real_without_other_modalities(self):
        label, score = ensemble_with_gnn("real", 0.9)
        self.assertEqual(label, "real")
        self.assertGreater(score, 0.5)

    def test_no_inputs(self):
        label, score = ensemble_with_gnn(None, None)
        self.assertEqual(label, "unknown")
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
