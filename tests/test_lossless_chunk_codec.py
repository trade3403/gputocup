import hashlib
import random
import struct
import unittest
import zlib
from engine.lossless_chunk_codec import (
    MAX_CHUNK, HEADER, MAGIC, RAW, ZLIB, encode_chunk, decode_chunk, iter_encode,
)


class ChunkCodecTests(unittest.TestCase):
    def encode(self, data, link=1e6):
        return encode_chunk(data, link_bps=link, decode_bps=1e9, clock=lambda: 0.0)

    def test_compressed_exact(self):
        data = b"\x00\x00\x80\x3f" * (MAX_CHUNK // 4)
        frame, info = self.encode(data)
        self.assertTrue(info["compressed"])
        self.assertEqual(decode_chunk(frame), data)

    def test_incompressible_raw(self):
        data = random.Random(42).randbytes(MAX_CHUNK)
        frame, info = self.encode(data)
        self.assertFalse(info["compressed"])
        self.assertEqual(decode_chunk(frame), data)

    def test_fast_link_raw(self):
        frame, info = self.encode(b"x" * 10000, link=1e12)
        self.assertFalse(info["compressed"])
        self.assertEqual(decode_chunk(frame), b"x" * 10000)

    def test_multiple_chunks(self):
        data = random.Random(1).randbytes(MAX_CHUNK + 123)
        frames = list(iter_encode(data, link_bps=1e6, decode_bps=1e9))
        self.assertEqual(len(frames), 2)
        self.assertEqual(b"".join(decode_chunk(f) for f, _ in frames), data)

    def test_corruption(self):
        for data in (b"x" * 10000, random.Random(1).randbytes(10000)):
            frame, _ = self.encode(data)
            bad = bytearray(frame)
            bad[-1] ^= 1
            with self.assertRaises(ValueError):
                decode_chunk(bad)

    def test_expansion_bound(self):
        body = zlib.compress(b"x" * (MAX_CHUNK * 2))
        frame = HEADER.pack(MAGIC, ZLIB, MAX_CHUNK, bytes(32)) + body
        with self.assertRaises(ValueError):
            decode_chunk(frame)

    def test_trailing_stream(self):
        data = b"x" * 10000
        frame = HEADER.pack(MAGIC, ZLIB, len(data), hashlib.sha256(data).digest()) + zlib.compress(data)
        for bad in (frame + b"x", frame[:-1], frame + zlib.compress(b"x")):
            with self.assertRaises(ValueError):
                decode_chunk(bad)

    def test_limits(self):
        for data in (b"", bytes(MAX_CHUNK + 1)):
            with self.assertRaises(ValueError):
                self.encode(data)
        for rate in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                self.encode(b"x", link=rate)
        for frame in (b"x", HEADER.pack(MAGIC, RAW, MAX_CHUNK+1, bytes(32))+b"x",
                      HEADER.pack(MAGIC, 2, 1, bytes(32))+b"x"):
            with self.assertRaises(ValueError):
                decode_chunk(frame)

if __name__ == "__main__":
    unittest.main()
