"""Authenticated direct TCP transport over mutually authenticated TLS.
Payload is opaque bytes (e.g. safetensors); never unpickle remote data.
Use private network, explicit peer certificates, and independent tensor schema checks.
"""
import hashlib
import hmac
import socket
import ssl
import struct
import time

MAGIC=b"CPU1"
HEADER=struct.Struct("!4sQQ32s")
MAX_FRAME=256*1024*1024
MAX_FRAMES=256
CHUNK=1024*1024

def tls_context(server, ca, cert, key):
    ctx=ssl.create_default_context(ssl.Purpose.CLIENT_AUTH if server else ssl.Purpose.SERVER_AUTH,cafile=ca)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_3
    ctx.verify_mode=ssl.CERT_REQUIRED
    ctx.load_cert_chain(cert,key)
    return ctx

class Channel:
    def __init__(self, sock, max_frame=MAX_FRAME, timeout=60, max_frames=MAX_FRAMES):
        if not isinstance(sock,ssl.SSLSocket) or not sock.getpeercert():
            raise ValueError("verified TLS peer required")
        if not 0<max_frame<=MAX_FRAME or not 0<max_frames<=MAX_FRAMES or not 0<timeout<=600:
            raise ValueError("invalid channel limits")
        self.sock=sock
        self.limit=max_frame
        self.frames=max_frames
        self.timeout=timeout
        self.tx=self.rx=0
        self.failed=False

    def close(self):
        self.failed=True
        self.sock.close()

    def _remaining(self,deadline):
        left=deadline-time.monotonic()
        if left<=0:
            raise TimeoutError("frame deadline exceeded")
        self.sock.settimeout(left)

    def _read(self,n,deadline):
        data=bytearray(n)
        view=memoryview(data)
        offset=0
        while offset<n:
            self._remaining(deadline)
            count=self.sock.recv_into(view[offset:offset+CHUNK])
            if not count:
                raise EOFError("truncated frame")
            offset+=count
        return data

    def _write(self,data,deadline):
        view=memoryview(data)
        for off in range(0,len(view),CHUNK):
            self._remaining(deadline)
            self.sock.sendall(view[off:off+CHUNK])

    def send(self,payload):
        if self.failed:
            raise RuntimeError("closed channel")
        if self.tx>=self.frames or not 0<len(payload)<=self.limit:
            raise ValueError("frame limit exceeded")
        deadline=time.monotonic()+self.timeout
        try:
            header=HEADER.pack(MAGIC,self.tx,len(payload),hashlib.sha256(payload).digest())
            self._write(header,deadline)
            self._write(payload,deadline)
            self.tx+=1
        except Exception:
            self.close()
            raise

    def receive(self):
        if self.failed:
            raise RuntimeError("closed channel")
        if self.rx>=self.frames:
            self.close()
            raise ValueError("frame count exceeded")
        deadline=time.monotonic()+self.timeout
        try:
            magic,seq,size,digest=HEADER.unpack(self._read(HEADER.size,deadline))
            if magic!=MAGIC or seq!=self.rx or not 0<size<=self.limit:
                raise ValueError("invalid frame header")
            payload=self._read(size,deadline)
            if not hmac.compare_digest(hashlib.sha256(payload).digest(),digest):
                raise ValueError("payload hash mismatch")
            self.rx+=1
            return payload
        except Exception:
            self.close()
            raise

def connect(host,port,context,server_name,timeout=10):
    if context.verify_mode!=ssl.CERT_REQUIRED or not context.check_hostname:
        raise ValueError("server verification required")
    with socket.create_connection((host,port),timeout=timeout) as raw:
        return context.wrap_socket(raw,server_hostname=server_name)

def accept(listener,context,timeout=10):
    if context.verify_mode!=ssl.CERT_REQUIRED:
        raise ValueError("client certificate required")
    listener.settimeout(timeout)
    raw,_=listener.accept()
    with raw:
        raw.settimeout(timeout)
        return context.wrap_socket(raw,server_side=True)
