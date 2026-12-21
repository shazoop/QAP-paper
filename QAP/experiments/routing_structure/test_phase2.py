import unittest
import numpy as np
from scipy import sparse
from data import LAYERS, RATES, SIDES, choose_gate, diagnostics, presence
from metrics import compact, deletion_delta, neighbor_counts, PAIR_MINIMUM, pair_metrics, tails
from selection import choose, rank_pair

class ProtocolTests(unittest.TestCase):
    def test_support(self):
        train=np.array([1,1,0,0]);test=np.array([96,95,100,0])
        result=diagnostics(train,test,100)
        self.assertEqual((result['eligible'],result['observed'],result['kept_events']),(1,2,96))
        self.assertEqual(set(presence(np.array([0,0,1,1]),np.array([0,1,0,1])).values()),{1})

    def test_global_gate(self):
        rows=[dict(block=l,side=s,bp=bp,passed=(l,s,bp)!=(27,'u',100))
              for l in LAYERS for s in SIDES for bp in RATES]
        self.assertEqual(choose_gate(rows),50)
        for row in rows:
            if row['block']==0:row['passed']=False
        self.assertIsNone(choose_gate(rows))

    def test_signed_nonunit(self):
        q=np.array([0.,2.]);v=q/np.linalg.norm(q); e=np.array([5.,1.])
        step=np.linalg.norm(q)*(-.25)
        self.assertEqual(deletion_delta(e@v,step),-.75)
        self.assertEqual(((e-.25*q)@v)**2-(e@v)**2,-.75)

    def test_rank_and_overlap(self):
        ids=np.array([7,5,2]);counts=np.zeros(8,dtype=int);counts[7]=9
        np.testing.assert_array_equal(rank_pair(ids,counts,12),[7,2])
        self.assertIsNone(rank_pair(ids,counts,0))
        np.testing.assert_allclose(pair_metrics(100,40,25,5,PAIR_MINIMUM),[.8,.25,.05])
        self.assertTrue(np.isnan(pair_metrics(30,9,10,0,10)[0]))
        self.assertEqual(pair_metrics(24,10,10,0,10)[0],1)
        self.assertEqual(pair_metrics(24,10,10,10,10)[0],0)
        self.assertEqual(choose([dict(degree=1,router=0,validation_mse=1),
                                 dict(degree=2,router=1,validation_mse=0)],1)['router'],0)

    def test_empty_corrected(self):
        graph=sparse.csr_matrix([[0,0],[0,1]])
        focus=np.ones((2,3))
        counts=neighbor_counts(graph,focus)
        deg=np.diff(graph.indptr); ids=np.arange(2)
        small=compact(counts,focus,ids,deg)
        self.assertEqual(small['raw'],0)
        self.assertTrue(np.isnan(small['corrected']))
        _,summary,_=tails(counts,focus,ids,deg)
        self.assertEqual(summary.iloc[1].capable,0)

if __name__=='__main__':unittest.main()
