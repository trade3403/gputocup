"""Optional bounded receive-buffer reuse, compatible with CPU1 mTLS frames.

Caller owns the writable buffer and must not read it until receive_into returns
success, nor reuse it while a consumer retains the returned view. Not kernel
zero-copy: TLS decryption and socket copies remain.
"""
import hashlib
import hmac
import socket
import time
from engine.tensor_transport import Channel, HEADER, MAGIC, CHUNK

class ReuseChannel(Channel):
    def __init__(self, sock, *args, **kwargs):
        super().__init__(sock, *args, **kwargs)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def receive_into(self, buffer):
        if self.failed:
            raise RuntimeError("closed channel")
        view = memoryview(buffer)
        if view.readonly or not view.c_contiguous:
            raise ValueError("writable contiguous buffer required")
        view = view.cast("B")
        if not 0 < len(view) <= self.limit:
            raise ValueError("invalid receive buffer capacity")
        if self.rx >= self.frames:
            self.close()
            raise ValueError("frame count exceeded")
        deadline = time.monotonic() + self.timeout
        try:
            magic, seq, size, digest = HEADER.unpack(self._read(HEADER.size, deadline))
            if magic != MAGIC or seq != self.rx or not 0 < size <= min(self.limit, len(view)):
                raise ValueError("invalid frame header or buffer capacity exceeded")
            target = view[:size]
            offset = 0
            while offset < size:
                self._remaining(deadline)
                count = self.sock.recv_into(target[offset:offset+CHUNK])
                if not count:
                    raise EOFError("truncated frame")
                offset += count
            if not hmac.compare_digest(hashlib.sha256(target).digest(), digest):
                raise ValueError("payload hash mismatch")
            self.rx += 1
            return target
        except Exception:
            self.close()
            raise
