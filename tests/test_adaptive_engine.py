import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import ssl
import subprocess
import tempfile
import time
import unittest

from engine.cpu_planner import Node, Stage, Edge, Link, plan, demo
from engine.tensor_transport import Channel, HEADER, MAGIC, tls_context, accept, connect

MiB=1024**2
GiB=1024**3

def mesh(nodes,rate=100*MiB):
    return {(a.name,b.name):Link(rate,.001) for a in nodes for b in nodes if a!=b}

class PlannerTests(unittest.TestCase):
    def test_memory_and_four_nodes(self):
        stages=[Stage(str(i),4*GiB,1*GiB,10) for i in range(4)]
        edges=[Edge(i,i+1,MiB) for i in range(3)]
        nodes=[Node(str(i),8*GiB,2*GiB,1) for i in range(4)]
        self.assertEqual(plan(stages,edges,nodes[:3],mesh(nodes))["status"],"infeasible")
        p=plan(stages,edges,nodes,mesh(nodes))
        self.assertEqual(p["status"],"planned")
        self.assertEqual(len(p["parts"]),4)
        self.assertEqual(p["transfer_bytes"],3*MiB)
        self.assertEqual([s for part in p["parts"] for s in part["stages"]],list("0123"))
        self.assertTrue(all(x["memory_bound"]<=x["budget"] for x in p["parts"]))

    def test_optional_fast_node(self):
        stages=[Stage("a",2*GiB,GiB,8),Stage("b",2*GiB,GiB,8)]
        nodes=[Node("8GB",8*GiB,2*GiB,1),Node("32GB",32*GiB,4*GiB,2)]
        p=plan(stages,[Edge(0,1,MiB)],nodes,mesh(nodes))
        self.assertEqual(len(p["parts"]),1)
        self.assertEqual(p["parts"][0]["node"],"32GB")
        self.assertEqual(p["serial_seconds"],8)

    def test_skip_aware_cut(self):
        stages=[Stage(str(i),2*GiB,0,1) for i in range(3)]
        nodes=[Node("a",5*GiB,0,1),Node("b",5*GiB,0,1)]
        edges=[Edge(0,1,MiB),Edge(1,2,MiB),Edge(0,1,128*MiB)]
        p=plan(stages,edges,nodes,mesh(nodes))
        self.assertEqual(p["parts"][0]["stages"],["0","1"])
        self.assertEqual(p["transfer_bytes"],MiB)

    def test_directional_link(self):
        stages=[Stage("a",3*GiB,0,1),Stage("b",3*GiB,0,1)]
        nodes=[Node("a",4*GiB,0,1),Node("b",4*GiB,0,1)]
        edges=[Edge(0,1,MiB)]
        self.assertEqual(plan(stages,edges,nodes,{})["status"],"infeasible")
        p=plan(stages,edges,nodes,{("b","a"):Link(MiB,0)})
        self.assertEqual([x["node"] for x in p["parts"]],["b","a"])
        self.assertEqual(p["serial_seconds"],3)
        with self.assertRaises(ValueError):
            plan(stages,[Edge(1,0,1)],nodes,mesh(nodes))

def certificates(root):
    def run(*args):
        subprocess.run(["openssl",*args],cwd=root,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    run("req","-x509","-newkey","rsa:2048","-nodes","-days","1","-subj","/CN=CI test CA","-keyout","ca.key","-out","ca.crt")
    for name,usage in [("server","serverAuth"),("client","clientAuth")]:
        run("req","-newkey","rsa:2048","-nodes","-subj",f"/CN={name}","-keyout",name+".key","-out",name+".csr")
        Path(root,name+".ext").write_text("extendedKeyUsage="+usage+"\n"+("subjectAltName=DNS:localhost\n" if name=="server" else ""))
        run("x509","-req","-in",name+".csr","-CA","ca.crt","-CAkey","ca.key","-CAcreateserial","-days","1","-extfile",name+".ext","-out",name+".crt")

def context(root,server):
    name="server" if server else "client"
    return tls_context(server,str(Path(root,"ca.crt")),str(Path(root,name+".crt")),str(Path(root,name+".key")))

def worker(root,ready,report,mode,limit):
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0))
            listener.listen(1)
            ready.send(listener.getsockname()[1])
            with accept(listener,context(root,True),timeout=20) as conn:
                ch=Channel(conn,max_frame=limit,timeout=30)
                if mode=="echo":
                    for _ in range(2):
                        payload=ch.receive()
                        ch.send(payload)
                    report.send(("ok",os.getpid()))
                else:
                    ch.receive()
                    report.send(("unexpected",os.getpid()))
    except (ValueError,ssl.SSLError,EOFError,TimeoutError,ConnectionError) as e:
        report.send((type(e).__name__,os.getpid()))

class TransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        certificates(self.tmp.name)
    def tearDown(self):
        self.tmp.cleanup()
    def session(self,mode,limit=16*MiB):
        ctx=mp.get_context("spawn")
        ready,send_ready=ctx.Pipe(False)
        report,send_report=ctx.Pipe(False)
        p=ctx.Process(target=worker,args=(self.tmp.name,send_ready,send_report,mode,limit))
        p.start()
        def cleanup():
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join(5)
        self.addCleanup(cleanup)
        self.assertTrue(ready.poll(25))
        return ready.recv(),report,p
    def result(self,report,p):
        self.assertTrue(report.poll(40))
        value,pid=report.recv()
        self.assertNotEqual(pid,os.getpid())
        p.join(5)
        self.assertEqual(p.exitcode,0)
        return value
    def test_lossless_two_process_roundtrip(self):
        port,report,p=self.session("echo")
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            ch=Channel(conn,max_frame=16*MiB)
            for size in (1024,8*MiB):
                data=os.urandom(size)
                start=time.perf_counter()
                ch.send(data)
                got=ch.receive()
                self.assertEqual(hashlib.sha256(got).digest(),hashlib.sha256(data).digest())
                self.assertEqual(data,got)
                print(json.dumps(dict(bytes=size,roundtrip_seconds=time.perf_counter()-start,scope="localhost TLS, not physical LAN")))
        self.assertEqual(self.result(report,p),"ok")
    def test_oversized_header_rejected_before_payload(self):
        port,report,p=self.session("reject",1024)
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            conn.sendall(HEADER.pack(MAGIC,0,1025,bytes(32)))
        self.assertEqual(self.result(report,p),"ValueError")
    def test_sequence_rejected(self):
        port,report,p=self.session("reject")
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            conn.sendall(HEADER.pack(MAGIC,1,1,bytes(32)))
        self.assertEqual(self.result(report,p),"ValueError")
    def test_digest_rejected(self):
        port,report,p=self.session("reject")
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            conn.sendall(HEADER.pack(MAGIC,0,1,bytes(32))+b"x")
        self.assertEqual(self.result(report,p),"ValueError")
    def test_missing_client_certificate_rejected(self):
        port,report,p=self.session("reject")
        ctx=ssl.create_default_context(cafile=str(Path(self.tmp.name,"ca.crt")))
        ctx.minimum_version=ssl.TLSVersion.TLSv1_3
        try:
            with connect("127.0.0.1",port,ctx,"localhost") as conn:
                conn.sendall(b"x")
                conn.recv(1)
        except (ssl.SSLError,ConnectionError):
            pass
        self.assertEqual(self.result(report,p),"SSLError")

if __name__=="__main__":
    unittest.main()
