"""Decision-boundary, completeness and pairing checks for repeated builds."""
import copy
from fractions import Fraction
import unittest

from pqo_builds_analyse import DS, METHODS, bootstrap, validate_rows, verdicts
from pqo_review_audit import departures


def cells():
    return {ds: [dict(pq=Fraction(1, 2), d_hnsw=Fraction(0), d_ivf=Fraction(-1, 20))
                 for _ in range(3)] for ds, *_ in DS}


def results():
    rows = {}
    for ds, _, _, n, d in DS:
        rows[ds] = []
        for seed in range(3):
            r = dict(protocol="shared-pq-v2", dataset=ds, seed=seed, n=n, d=d, nq=2000,
                     same_codes_verified=True, build_threads=8,
                     codebook_sha256="a" * 64, codes_sha256="b" * 64, runner_sha256="c" * 64)
            r["per_query_hits"] = {m: [10] * 2000 for m in METHODS}
            r.update({m: 1.0 for m in METHODS})
            rows[ds].append(r)
    return rows


class DecisionTests(unittest.TestCase):
    def test_small_h1_difference_can_hide_equal_large_departures(self):
        r = results()['sift'][0]
        r['per_query_hits']['pq_scan'] = [8] * 2000
        r['per_query_hits']['hnsw_f32'] = [9] * 2000
        r['per_query_hits']['hnsw_pq'] = [7] * 2000
        ef, eq = departures(r)
        self.assertEqual((ef, eq), (Fraction(1, 10), Fraction(1, 10)))
        self.assertEqual(ef - eq, 0)

    def test_quantised_scan_is_not_a_float_recall_upper_bound(self):
        r = results()['sift'][0]
        r['per_query_hits']['pq_scan'] = [8] * 2000
        r['per_query_hits']['hnsw_pq'] = [9] * 2000
        ef, eq = departures(r)
        self.assertEqual((ef, eq), (0, Fraction(-1, 10)))

    def test_strict_tolerance_boundary(self):
        q = cells()
        self.assertTrue(all(verdicts(q).values()))
        q["sift"][0]["d_hnsw"] = Fraction(1, 100)
        self.assertFalse(verdicts(q)["B1"])
        self.assertFalse(verdicts(q)["B2"])

    def test_sign_change_and_zero_do_not_support_b3(self):
        for value in (Fraction(1, 20), Fraction(0)):
            q = cells()
            q["quora-mxbai"][1]["d_ivf"] = value
            self.assertFalse(verdicts(q)["B3"])

    def test_incomplete_builds_cannot_support_predictions(self):
        q = cells()
        q["sift"].pop()
        with self.assertRaises(ValueError):
            verdicts(q)

    def test_duplicate_seeds_unmatched_codes_and_wrong_recall_rejected(self):
        rows = results()
        validate_rows(rows)
        for field, value in (("seed", 1), ("same_codes_verified", False), ("pq_scan", .9)):
            changed = copy.deepcopy(rows)
            changed["sift"][0][field] = value
            with self.assertRaises(ValueError):
                validate_rows(changed)

    def test_query_pairing_cancels_identical_errors(self):
        r = results()["sift"][0]
        # Quantised recall varies across queries, but the two indexes agree per query.
        for method in ("pq_scan", "hnsw_pq"):
            r["per_query_hits"][method] = [0, 10] * 1000
        ci = bootstrap(r, reps=100)
        self.assertEqual(ci["d_hnsw"], [0, 0])
        self.assertLess(ci["pq"][0], ci["pq"][1])


if __name__ == "__main__":
    unittest.main()
