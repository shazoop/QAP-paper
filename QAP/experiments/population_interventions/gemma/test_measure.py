"""CPU contract checks for the numerical primitives used on the GPU."""
import unittest
import numpy as np
import pandas as pd
import torch
if __package__:
    from .measure import basis, branch, index_edits, remove
else:
    from measure import basis, branch, index_edits, remove


class MeasureTests(unittest.TestCase):
    def test_unfiltered_signed_column_nonunit_writes(self):
        D=torch.tensor([[2.,0.],[2.,3.]],dtype=torch.float64)
        A=torch.tensor([[1.],[-2.]],dtype=torch.float64)
        # The second write need not be scored. It still reverses the projection onto the first.
        V,direct,full=basis(D,A)
        self.assertEqual((-2*direct[:,0])[0].item(),-4.)
        self.assertEqual((-2*full[:,0])[0].item(),4.)
        torch.testing.assert_close(full,V@D.T@A)

    def test_residual_and_scale(self):
        directions=torch.tensor([[2.,3.],[5.,4.]])
        codes=torch.tensor([[1.,2.],[4.,5.]])
        scale=.25
        residual=torch.tensor([[2.,-4.],[6.,1.]])
        x=3+scale*(codes@directions)+residual
        take=remove(x,codes[:,0],directions[0],scale)
        torch.testing.assert_close(take,3+scale*codes[:,1:]*directions[1]+residual)
        torch.testing.assert_close(remove(x,torch.zeros(2),directions[0],scale),x)

    def test_shared_edits(self):
        h=np.array([[1.,0.,0.],[0.,3.,5.],[6.,0.,0.]],np.float32)
        frame=pd.DataFrame(dict(read=[0,0,2],source_support=[2,2,1]))
        edits,index=index_edits(h,frame)
        np.testing.assert_array_equal(edits['row'],[0,2,1])
        np.testing.assert_array_equal(edits['read'],[0,0,2])
        np.testing.assert_array_equal(edits['dose'],[1.,6.,5.])
        np.testing.assert_array_equal(index,[0,1,0,1,2])

    def test_mixed_native_lengths_tail_and_order(self):
        lengths=np.array([3,2,3,3,2,2,3])
        x=torch.arange(len(lengths),dtype=torch.float32)[:,None].repeat(1,2)
        seen=[]
        def fake_mlp(batch):
            self.assertEqual(batch.dtype,torch.bfloat16)
            self.assertEqual(batch.shape[0],1)
            seen.append(batch.shape[1])
            return batch+10*batch.shape[1]
        actual=branch(fake_mlp,x,lengths)
        self.assertEqual(seen,[2,2,3,3])
        torch.testing.assert_close(actual,x+10*torch.tensor(lengths)[:,None])


if __name__=='__main__':
    unittest.main(verbosity=2)
