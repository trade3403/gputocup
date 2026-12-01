import hashlib,hmac,os,socket,struct,subprocess,time
from pathlib import Path
key=os.environ["GPUCPU_TEST_KEY"].encode()
host=os.environ["GPUCPU_TEST_BIND"]
s=socket.socket()
s.settimeout(1200)
s.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
s.bind((host,0))
s.connect((host,28833))
def read(n):
    out=bytearray()
    while len(out)<n:
        b=s.recv(n-len(out))
        if not b: raise RuntimeError("EOF")
        out.extend(b)
    return bytes(out)
def num(): return struct.unpack("!I",read(4))[0]
a=os.urandom(32)
s.sendall(a)
b=read(32)
def mac(role,p=b""): return hmac.digest(key,b"GPUCPU/1 "+role+b" "+a+b+p,"sha256")
assert hmac.compare_digest(read(32),mac(b"server"))
s.sendall(mac(b"worker"))
assert read(1)==bytes([1])
p=b"4 8589934592 8589934592"
s.sendall(bytes([len(p)])+p+mac(b"inventory",p))
assert hmac.compare_digest(read(32),mac(b"receipt",p))
manifest=read(num())
assert hmac.compare_digest(read(32),mac(b"assignment",manifest))
rank,*pairs=manifest.decode().split()
for i,ip in enumerate(pairs[::2]): os.environ["GPUCPU_NODE_"+str(i)]=ip
for _ in range(num()):
    meta=read(num())
    digest=read(32)
    assert hmac.compare_digest(read(32),mac(b"weight",meta+digest))
    name,size=meta.decode().split()
    path=Path("results/qwen")/name
    assert path.is_file() and path.stat().st_size==int(size)
    with path.open("rb") as f: assert hashlib.file_digest(f,"sha256").digest()==digest
    s.sendall(bytes([0,1]))
print("LINUX_WEIGHTS_VERIFIED waiting for signed start",flush=True)
assert hmac.compare_digest(read(32),mac(b"start"))
s.close()
os.environ["GPUCPU_AUTHENTICATED_VPN"]="1"
os.environ["PIPELINE_MODE"]="fused"
subprocess.run(["/tmp/mixed",rank,*pairs[1::2]],check=True,timeout=300)
print("LINUX_AUTO_MODEL_PASS",flush=True)
