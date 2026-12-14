import math
import os
import struct
import unittest
import zlib
from codec import encode,decode,shuffle4,unshuffle4,HEADER

class ConfidenceCodecTests(unittest.TestCase):
    def test_exact_bytes_and_raw_fallback(self):
        for payload in (b'CIF1'+bytes(30000),b'CIF1'+os.urandom(4096),b'CIF1',b'CIF1'+b'abcde'*97):
            wire,stats=encode(payload)
            self.assertEqual(decode(wire),payload);self.assertLessEqual(len(wire),len(payload))
        raw=b'CIF1'+os.urandom(4096);wire,stats=encode(raw)
        self.assertEqual(stats['mode'],'raw')
    def test_shuffle_and_invalid_streams(self):
        for size in range(1,18):
            data=bytes(range(size));self.assertEqual(unshuffle4(shuffle4(data),size),data)
        wire,_=encode(b'CIF1'+bytes(10000))
        with self.assertRaises(ValueError):decode(wire[:-1])
        bad=bytearray(wire);bad[16]^=1
        with self.assertRaises(ValueError):decode(bytes(bad))
        body=zlib.compress(bytes(1000));bad=HEADER.pack(b'CL25',1,4,len(body),0)+body
        with self.assertRaises(ValueError):decode(bad)
    def test_anchor_reduction_before_interpolation_not_equivalent(self):
        sigmoid=lambda x:1/(1+math.exp(-x))
        # Two adjacent pixels, anchors swap which has maximum logit.
        original=max(sigmoid((-4-8)/2),sigmoid((-8-4)/2))
        reduced=(sigmoid(max(-4,-8))+sigmoid(max(-8,-4)))/2
        self.assertLess(original,.01);self.assertGreater(reduced,.01)

if __name__=='__main__':unittest.main()
