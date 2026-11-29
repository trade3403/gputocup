import socket
import multiprocessing as mp
import unittest
from test_adaptive_engine import TransportTests, context, MiB
from engine.tensor_transport import connect, accept, HEADER, MAGIC
from engine.tensor_transport_reuse import ReuseChannel

def corrupt_worker(root, ready):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen(1)
        ready.send(listener.getsockname()[1])
        with accept(listener,context(root,True),timeout=20) as conn:
            conn.sendall(HEADER.pack(MAGIC,0,3,bytes(32))+b"abc")

class ReuseTests(TransportTests):
    # Inherited tests retain the original protocol's security regressions.
    def test_reuse_interoperability(self):
        port, report, p = self.session("echo")
        with connect("127.0.0.1", port, context(self.tmp.name,False), "localhost") as conn:
            ch = ReuseChannel(conn,max_frame=16*MiB)
            buf = bytearray(8*MiB)
            for payload in (b"x"*1024, b"y"*(8*MiB)):
                ch.send(payload)
                got = ch.receive_into(buf)
                self.assertIs(got.obj,buf)
                self.assertEqual(got,payload)
            self.assertEqual(conn.getsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY),1)
        self.assertEqual(self.result(report,p),"ok")

    def test_readonly_does_not_consume(self):
        port, report, p = self.session("echo")
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            ch=ReuseChannel(conn)
            with self.assertRaises(ValueError):
                ch.receive_into(b"readonly")
            self.assertEqual(ch.rx,0)
            self.assertFalse(ch.failed)
            for data in (b"abc",b"defg"):
                ch.send(data)
                self.assertEqual(ch.receive_into(bytearray(16)),data)
        self.assertEqual(self.result(report,p),"ok")

    def test_reuse_digest_rejected(self):
        ctx=mp.get_context("spawn")
        rd,wr=ctx.Pipe(False)
        p=ctx.Process(target=corrupt_worker,args=(self.tmp.name,wr))
        p.start()
        wr.close()
        try:
            self.assertTrue(rd.poll(20))
            with connect("127.0.0.1",rd.recv(),context(self.tmp.name,False),"localhost") as conn:
                ch=ReuseChannel(conn)
                with self.assertRaisesRegex(ValueError,"hash mismatch"):
                    ch.receive_into(bytearray(16))
                self.assertTrue(ch.failed)
                self.assertEqual(ch.rx,0)
            p.join(5)
            self.assertEqual(p.exitcode,0)
        finally:
            rd.close()
            if p.is_alive():
                p.terminate()
                p.join(5)

    def test_undersized_buffer_fails_closed(self):
        # Server's echo loop expects two frames; this case closes after one.
        port,report,p=self.session("echo")
        with connect("127.0.0.1",port,context(self.tmp.name,False),"localhost") as conn:
            ch=ReuseChannel(conn)
            ch.send(b"a"*1024)
            with self.assertRaises(ValueError):
                ch.receive_into(bytearray(8))
            self.assertTrue(ch.failed)
            with self.assertRaises(RuntimeError):
                ch.receive_into(bytearray(1024))
        self.assertIn(self.result(report,p),("EOFError","SSLError","ConnectionResetError","BrokenPipeError"))

if __name__=="__main__":
    unittest.main()
