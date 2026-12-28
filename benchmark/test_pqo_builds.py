"""Regression checks for the same-code experiment; requires numpy and FAISS."""
import unittest

import faiss
import numpy as np

from pqo_builds import original_ids, shared_pq_hnsw


class SharedCodeTests(unittest.TestCase):
    def test_codes_and_exhaustive_scores_survive_permutation(self):
        faiss.omp_set_num_threads(2)
        rng = np.random.RandomState(17)
        training = rng.normal(size=(10000, 32)).astype("float32")
        base = training[:1000]
        queries = rng.normal(size=(40, 32)).astype("float32")
        pq = faiss.IndexPQ(32, 4, 8)
        pq.pq.cp.seed = 1000
        pq.train(training)
        pq.add(base)
        perm = rng.permutation(len(base))
        graph = shared_pq_hnsw(pq, degree=16)
        graph.add(np.ascontiguousarray(base[perm]))
        storage = faiss.downcast_index(graph.storage)
        np.testing.assert_array_equal(
            faiss.vector_to_array(pq.pq.centroids), faiss.vector_to_array(storage.pq.centroids))
        np.testing.assert_array_equal(
            faiss.vector_to_array(storage.codes).reshape(len(base), -1),
            faiss.vector_to_array(pq.codes).reshape(len(base), -1)[perm])
        dist, ids = pq.search(queries, 10)
        other_dist, other_ids = storage.search(queries, 10)
        np.testing.assert_array_equal(ids, original_ids(other_ids, perm))
        np.testing.assert_allclose(dist, other_dist, rtol=1e-6, atol=1e-6)
        graph.hnsw.efSearch = len(base)
        graph_dist, graph_ids = graph.search(queries, 10)
        # Even efSearch=N does not promise an exhaustive traversal. Verify the
        # score of every returned ID, without assuming perfect graph recall.
        mapped_ids = original_ids(graph_ids, perm)
        self.assertTrue(np.all((mapped_ids >= 0) & (mapped_ids < len(base))))
        for row in mapped_ids:
            self.assertEqual(len(set(row.tolist())), len(row))
        all_dist, all_ids = pq.search(queries, len(base))
        distance_by_id = np.empty_like(all_dist)
        np.put_along_axis(distance_by_id, all_ids, all_dist, axis=1)
        expected = np.take_along_axis(distance_by_id, mapped_ids, axis=1)
        np.testing.assert_allclose(expected, graph_dist, rtol=1e-6, atol=1e-6)

    def test_runtime_cache_sizes_are_not_serialised_index_bytes(self):
        # Allocation-only fixtures; these zero-filled codebooks are not search models.
        pq = faiss.IndexPQ(16, 2, 8)
        pq.is_trained = True
        stored = len(faiss.serialize_index(pq))
        pq.pq.compute_sdc_table()
        self.assertEqual(pq.pq.centroids.size() * 4, 4 * 256 * 16)
        self.assertEqual(pq.pq.sdc_table.size() * 4, 4 * 2 * 256**2)
        self.assertEqual(len(faiss.serialize_index(pq)), stored)
        coarse = faiss.IndexFlatL2(16)
        coarse.add(np.zeros((4, 16), dtype='float32'))
        ivf = faiss.IndexIVFPQ(coarse, 16, 4, 2, 8)
        ivf.is_trained = True
        ivf.use_precomputed_table = 1
        stored = len(faiss.serialize_index(ivf))
        ivf.precompute_table()
        self.assertEqual(ivf.precomputed_table.size() * 4, 4 * 4 * 2 * 256)
        self.assertEqual(len(faiss.serialize_index(ivf)), stored)

    def test_missing_id_is_preserved(self):
        np.testing.assert_array_equal(
            original_ids(np.array([[0, 2, -1]]), np.array([2, 0, 1])), [[2, 1, -1]])


if __name__ == "__main__":
    unittest.main()
