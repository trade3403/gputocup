import random
import unittest
from engine.lossless_chunk_codec import MAX_CHUNK,decode_chunk
from engine.lossless_codec_v2 import encode_chunk_v2

class V2Tests(unittest.TestCase):
    def encode(self,data,link=1e6):
        return encode_chunk_v2(data,link_bps=link,decode_bps=1e9,clock=lambda:0.0)
    def test_random_early_reject(self):
        data=random.Random(42).randbytes(MAX_CHUNK)
        frame,info=self.encode(data)
        self.assertFalse(info["full_trial"])
        self.assertEqual(info["reason"],"sample_incompressible")
        self.assertEqual(decode_chunk(frame),data)
    def test_fast_link_bound(self):
        frame,info=self.encode(bytes(MAX_CHUNK),link=1e9)
        self.assertEqual(info["reason"],"decode_cost_bound")
        self.assertFalse(info["full_trial"])
        self.assertEqual(decode_chunk(frame),bytes(MAX_CHUNK))
    def test_repeated_compressed(self):
        data=b"abcd"*(MAX_CHUNK//4)
        frame,info=self.encode(data)
        self.assertTrue(info["full_trial"])
        self.assertTrue(info["compressed"])
        self.assertEqual(decode_chunk(frame),data)
    def test_small_chunk(self):
        data=b"x"*123
        frame,info=self.encode(data)
        self.assertTrue(info["full_trial"])
        self.assertIsNone(info["sample_ratio"])
        self.assertEqual(decode_chunk(frame),data)
    def test_mixed_and_shifted_windows_exact(self):
        rng=random.Random(7)
        for data in (rng.randbytes(MAX_CHUNK//2)+bytes(MAX_CHUNK//2),
                     bytes(16000)+rng.randbytes(MAX_CHUNK-16000),
                     rng.randbytes(32768)*32):
            frame,_=self.encode(data)
            self.assertEqual(decode_chunk(frame),data)
    def test_invalid_rates_and_sizes(self):
        for data in (b"",bytes(MAX_CHUNK+1)):
            with self.assertRaises(ValueError):
                self.encode(data)
        for rate in (0,-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                self.encode(b"x",link=rate)
    def test_corruption(self):
        for data in (bytes(MAX_CHUNK),random.Random(42).randbytes(MAX_CHUNK)):
            frame,_=self.encode(data)
            bad=bytearray(frame)
            bad[-1]^=1
            with self.assertRaises(ValueError):
                decode_chunk(bad)

if __name__=="__main__":
    unittest.main()
