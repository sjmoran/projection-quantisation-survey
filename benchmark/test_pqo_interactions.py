"""Tests of attribution controls, not of a desired experimental result."""
import unittest
import faiss
import numpy as np
from pqo_builds import shared_pq_hnsw
from pqo_interactions import copy_topology,topology_digest,traced_search

class AttributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        faiss.omp_set_num_threads(1)
        r=np.random.RandomState(29)
        cls.x=r.randn(10000,16).astype('float32')
        cls.queries=r.randn(12,16).astype('float32')
        pq=faiss.IndexPQ(16,2,8);pq.train(cls.x)
        cls.f=faiss.IndexHNSWFlat(16,8);cls.f.add(cls.x[:1000])
        cls.q=shared_pq_hnsw(pq,degree=8);cls.q.add(cls.x[:1000])
        exact=faiss.IndexFlatL2(16);exact.add(cls.x[:1000])
        cls.gt=exact.search(cls.queries,10)[1]

    def test_swap_preserves_topology_and_storage(self):
        target=faiss.clone_index(self.q)
        before=faiss.vector_to_array(faiss.downcast_index(target.storage).codes)
        copy_topology(self.f,target)
        self.assertEqual(topology_digest(self.f),topology_digest(target))
        np.testing.assert_array_equal(before,faiss.vector_to_array(faiss.downcast_index(target.storage).codes))
        # A round trip must reproduce the original search, not only equal arrays.
        copy_topology(self.q,target)
        d,i=self.q.search(self.queries,10);d2,i2=target.search(self.queries,10)
        np.testing.assert_array_equal(i,i2);np.testing.assert_array_equal(d,d2)

    def test_accept_all_trace_preserves_search_and_contains_results(self):
        for index in (self.f,self.q):
            ids,hits,counts,samples=traced_search(index,self.queries,self.gt,16)
            for j in range(len(ids)):
                self.assertGreaterEqual(hits[j],len(set(ids[j]) & set(self.gt[j])))
                self.assertGreaterEqual(counts[j],10)
            for j,sample in enumerate(samples):
                self.assertTrue(set(ids[j]) <= set(sample))
                self.assertEqual(hits[j],len(set(self.gt[j]) & set(sample)))

    def test_reject_mismatched_item_counts(self):
        target=faiss.IndexHNSWFlat(16,8)
        with self.assertRaises(ValueError):copy_topology(self.f,target)

if __name__=='__main__':unittest.main()
