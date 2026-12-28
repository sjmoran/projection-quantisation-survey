import unittest
import numpy as np
import pqo_calibration as C


class CalibrationControls(unittest.TestCase):
    def test_common_calibration_uses_training_subset_not_full_mean(self):
        x=np.arange(320,dtype=np.float32).reshape(20,16)
        selection=np.random.RandomState(0).choice(20,7,replace=False)
        target=x[selection].mean(0).astype(np.float32)
        got,mean=C.shared_calibration(x,target,sample_size=7)
        np.testing.assert_array_equal(got,selection)
        np.testing.assert_array_equal(mean,target)
        self.assertFalse(np.array_equal(mean,x.mean(0)))
        with self.assertRaises(ValueError):
            C.shared_calibration(x,x.mean(0),sample_size=7)

    def test_archive_check_detects_per_query_mismatch_even_with_same_mean(self):
        C.assert_archive_hits([1,9],np.array([.1,.9]),.5)
        with self.assertRaises(AssertionError):
            C.assert_archive_hits([9,1],np.array([.1,.9]),.5)

    def test_scoring_change_preserves_signs_and_exact_rerank(self):
        rng=np.random.RandomState(3);xb=rng.randn(120,16).astype(np.float32);xq=rng.randn(6,16).astype(np.float32)
        mean=xb[:40].mean(0);directions=rng.randn(16,16).astype(np.float32)
        gt=C.P.exact_gt(xb,xq,'euclidean');C.faiss.omp_set_num_threads(1)
        sym=C.binary_eval(xb,xq,gt,mean,directions,'euclidean')
        asym=C.asymmetric_eval(xb,xq,gt,mean,directions,'euclidean',sym['codes_sha256'])
        self.assertEqual(sym['codes_sha256'],asym['codes_sha256'])
        for row in (sym,asym):
            self.assertTrue(all(r>=n for r,n in zip(row['rerank_hits'],row['native_hits'])))


if __name__=='__main__':
    unittest.main()
