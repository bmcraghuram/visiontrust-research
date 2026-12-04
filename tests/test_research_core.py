import unittest
import torch
from visiontrust.research_core import Sara, OldHead, stats, loss, followup_objective, extract_features
from types import SimpleNamespace
class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def test_counts_and_void(self):
        p=torch.tensor([[[1.,1.],[0.,0.]]])
        m=torch.tensor([[[1,3],[2,2]]])
        r=stats(p,m)
        self.assertEqual(r["iou"].item(),1)
        self.assertEqual(r["dice"].item(),1)
        self.assertEqual(r["strict_iou"].item(),.5)
    def test_checkpoint_keys(self):
        h=Sara("full",torch.ones(2,384))
        self.assertNotIn("prototype",h.state_dict())
        h2=Sara("full",torch.ones(2,384))
        h2.load_state_dict(h.state_dict(),strict=True)
        x=torch.randn(1,4,384,16,16)
        self.assertTrue(torch.equal(h(x),h2(x)))
        with self.assertRaises(ValueError):
            Sara("full")
    def test_heads_and_gradients(self):
        x=torch.randn(1,4,384,16,16)
        m=torch.ones(1,224,224,dtype=torch.long)
        h=Sara("no_prototype")
        self.assertEqual(h(x).shape,(1,224,224))
        self.assertEqual(OldHead()(x[:,-1]).shape,(1,224,224))
        val=followup_objective(h,x,m,"consistency",x*.9)
        self.assertTrue(torch.isfinite(val))
        val.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in h.parameters()))
    def test_feature_paths(self):
        class Stub:
            def __call__(self,**kw):
                a=torch.ones(1,257,384)
                return SimpleNamespace(last_hidden_state=2*a,hidden_states=[i*a for i in range(13)])
        x=torch.zeros(1,3,224,224)
        self.assertEqual(extract_features(Stub(),x,True).mean().item(),2)
        f=extract_features(Stub(),x,False)
        self.assertEqual(f.shape,(1,4,384,16,16))
        self.assertEqual(f[0,-1].mean().item(),12)
    def test_loss_finite(self):
        m=torch.full((1,224,224),3,dtype=torch.long)
        self.assertTrue(torch.isfinite(loss(torch.zeros(1,224,224),m,True)))
if __name__=="__main__":
    unittest.main()
