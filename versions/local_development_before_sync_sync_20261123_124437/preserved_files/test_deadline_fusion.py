import unittest
import torch
from deadline_fusion import retain_agents


class FusionTests(unittest.TestCase):
    def test_drop_whole_slot_not_zero_latent(self):
        x=torch.tensor([1.,100.,3.]).reshape(3,1,1,1)
        psm=torch.arange(3.).reshape(3,1,1,1)
        affine=torch.arange(1*3*3*2*3.).reshape(1,3,3,2,3)
        req=torch.ones(3,1,1,1)
        inputs=(x,psm,torch.tensor([3]),affine,req)
        filtered=retain_agents(inputs,[0,2])
        self.assertEqual(filtered[0].max().item(),3.)
        self.assertEqual(filtered[1].flatten().tolist(),[0.,2.])
        self.assertEqual(filtered[2].tolist(),[2])
        torch.testing.assert_close(filtered[3][0,0,1],affine[0,0,2])
        torch.testing.assert_close(filtered[3][0,1,0],affine[0,2,0])
        self.assertIs(retain_agents(inputs,[0,1,2]),inputs)

    def test_all_remote_missing_preserves_ego(self):
        inputs=(torch.ones(2,3,4,4),torch.ones(2,2,4,4),torch.tensor([2]),
                torch.zeros(1,2,2,2,3),torch.ones(2,1,8,8))
        result=retain_agents(inputs,[0])
        self.assertEqual(len(result[0]),1);self.assertEqual(result[3].shape,(1,1,1,2,3))
        with self.assertRaises(ValueError):retain_agents(inputs,[1])


if __name__=='__main__':unittest.main(verbosity=2)
