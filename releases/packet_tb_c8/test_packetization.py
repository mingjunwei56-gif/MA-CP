import unittest
from packetization import pack,unpack


class PackingTests(unittest.TestCase):
    def test_byte_roundtrip_and_ledger(self):
        for tbs in (17,161,421):
            for size in (1,100,150,153,154,256,1200,2000):
                with self.subTest(tbs=tbs,size=size):
                    payload=bytes(i%256 for i in range(size));blocks=pack(payload,tbs,sn=17)
                    self.assertEqual(unpack([b['wire'] for b in reversed(blocks)],sn=17),payload)
                    self.assertEqual(sum(len(b['wire']) for b in blocks),size+32+sum(b['rlc_header_bytes']+b['sl_mac_header_bytes']+b['mac_sdu_subheader_bytes']+b['padding_bytes'] for b in blocks))
                    self.assertTrue(all(len(b['wire'])==tbs for b in blocks))
    def test_any_missing_segment_prevents_delivery(self):
        blocks=pack(b'x'*1200,161)
        for i in range(len(blocks)):
            self.assertIsNone(unpack([b['wire'] for j,b in enumerate(blocks) if j!=i]))
    def test_duplicate_allowed_conflict_and_wrong_sn_rejected(self):
        blocks=pack(b'x'*1200,421,sn=8);raw=[b['wire'] for b in blocks]
        self.assertEqual(unpack(raw+[raw[0]],sn=8),b'x'*1200)
        with self.assertRaises(ValueError):unpack(raw,sn=7)
        corrupt=bytearray(raw[0]);corrupt[12]^=1
        with self.assertRaises(ValueError):unpack(raw+[bytes(corrupt)],sn=8)
    def test_mac_length_field_boundary(self):
        from packetization import mac_wrap
        a,sub,_=mac_wrap(b'x'*255,300);self.assertEqual(sub,2)
        b,sub,_=mac_wrap(b'x'*256,300);self.assertEqual(sub,3)
        self.assertEqual(a[4]&64,0);self.assertEqual(b[4]&64,64)


if __name__=='__main__':unittest.main()
