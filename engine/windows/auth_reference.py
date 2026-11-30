"""Loopback-only interoperability fixture; not a production coordinator."""
import hashlib
import hmac
import os
import secrets
import socket

def read_exact(conn, n):
    data = bytearray()
    while len(data) < n:
        chunk = conn.recv(n-len(data))
        if not chunk:
            raise EOFError("truncated frame")
        data.extend(chunk)
    return bytes(data)

def proof(key, role, a, b):
    return hmac.digest(key, b"GPUCPU/1 " + role + b" " + a + b, "sha256")

def serve(conn, key):
    conn.settimeout(5)
    a = read_exact(conn, 32)
    b = secrets.token_bytes(32)
    conn.sendall(b + proof(key, b"server", a, b))
    valid = hmac.compare_digest(read_exact(conn, 32), proof(key, b"worker", a, b))
    conn.sendall(bytes([int(valid)]))
    return valid

if __name__ == "__main__":
    key = os.environ["GPUCPU_TEST_KEY"].encode("ascii")
    if len(key) != 64:
        raise ValueError("invalid test key length")
    with socket.socket() as listener:
        listener.bind((os.environ.get("GPUCPU_TEST_BIND", "127.0.0.1"), 28833))
        listener.listen(1)
        listener.settimeout(300)
        print("READY", flush=True)
        conn, _ = listener.accept()
        with conn:
            if not serve(conn, key):
                raise SystemExit(1)
        print("AUTH_REFERENCE_PASS", flush=True)
