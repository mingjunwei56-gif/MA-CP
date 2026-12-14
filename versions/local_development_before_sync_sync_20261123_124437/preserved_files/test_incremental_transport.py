"""CPU hooks: actual identity routing, scene reset and reference isolation."""
import unittest
import torch
from incremental_transport import IncrementalTransport


class Compressor(torch.nn.Module):
    def __init__(self):
        super().__init__();self.encoder=torch.nn.Identity()


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.naive_compressor_list=torch.nn.ModuleList([Compressor() for _ in range(3)])
    def forward(self,content):
        return [c.encoder(content['features']) for c in self.naive_compressor_list]


def content(ids,ego=True):
    values={'e':.1,'a':1.1,'b':2.1}
    return dict(cav_id_list=ids,_ego_flag=ego,
                features=torch.stack([torch.full((4,4,4),values[i]) for i in ids]))


class HookTests(unittest.TestCase):
    def test_routing_reference_and_scene(self):
        model=Model();adapter=IncrementalTransport(model)
        adapter.begin_frame(0,0)
        first=content(['e','a','b']);result=model(first)
        self.assertEqual(adapter.totals['full_messages'],6)
        for tensor in result:
            self.assertTrue(torch.equal(tensor.half(),first['features'].half()))
        adapter.enabled=False;model(first)
        self.assertEqual(adapter.totals['messages'],6)
        adapter.enabled=True
        model(content(['b','e','a'],ego=False))
        self.assertEqual(adapter.totals['messages'],6)
        adapter.begin_frame(1,0)
        model(content(['e','b','a']))
        self.assertEqual(adapter.totals['delta_messages'],6)
        self.assertTrue(all(e['positions']==0 for e in adapter.events[-6:]))
        adapter.begin_frame(2,1);model(first)
        self.assertEqual(adapter.totals['full_messages'],12)
        self.assertTrue(all(e['version']==0 for e in adapter.events[-6:]))
        adapter.close();model(first)
        self.assertEqual(adapter.totals['messages'],18)


if __name__=='__main__':unittest.main()
