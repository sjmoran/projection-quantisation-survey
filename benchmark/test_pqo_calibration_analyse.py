import unittest
from pqo_calibration_analyse import paired_interval,old_values


class CalibrationAnalysis(unittest.TestCase):
    def test_pairing_can_remove_all_query_variance(self):
        out=paired_interval([2,5,8],[1,4,7],reps=200)
        self.assertEqual(out,dict(mean=.1,lo=.1,hi=.1))

    def test_calibration_contrast_preserves_sign(self):
        out=paired_interval([0,2,4],[1,3,5],reps=200)
        self.assertEqual(out,dict(mean=-.1,lo=-.1,hi=-.1))

    def test_incomplete_legacy_seeds_rejected(self):
        with self.assertRaises(ValueError):old_values([dict(P='ITQ',param='hamming',seed='0',recall='.8')],'ITQ','hamming')


if __name__=='__main__':unittest.main()
