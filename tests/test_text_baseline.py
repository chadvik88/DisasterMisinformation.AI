import unittest

from ensemble import ensemble_with_gnn
from text_baseline import predict_text


class TextBaselineTests(unittest.TestCase):
    def test_a_hoax_tweet_is_fake(self):
        label, confidence = predict_text("This flood photo is a hoax and was photoshopped.")
        self.assertEqual(label, "fake")
        self.assertGreater(confidence, 0.5)

    def test_a_confirmed_report_is_real(self):
        label, confidence = predict_text("USGS confirmed a magnitude 6.4 quake and authorities evacuated the coast.")
        self.assertEqual(label, "real")
        self.assertGreater(confidence, 0.5)

    def test_baseline_fake_is_not_overruled_by_a_missing_image(self):
        label, confidence = predict_text("Doctored video, this disaster is fake.")
        final, score = ensemble_with_gnn(label, confidence)
        self.assertEqual(final, "fake")
        self.assertLess(score, 0.5)


if __name__ == "__main__":
    unittest.main()
