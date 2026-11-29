import threading
import unittest
from engine.transport_pipeline import choose_depth, run_pipeline

class PipelineTests(unittest.TestCase):
    def test_policy(self):
        self.assertEqual(choose_depth(10,30,.01,.01),2)
        self.assertEqual(choose_depth(10,29,.01,.01),1)
        self.assertEqual(choose_depth(10,30,0,.01),1)
        with self.assertRaises(ValueError):
            choose_depth(10,19,.01,.01)
        with self.assertRaises(ValueError):
            choose_depth(10,30,float("nan"),.01)

    def test_order_and_owner(self):
        for depth in (1,2):
            got=[]
            owners=set()
            def exchange(p):
                got.append(p)
                owners.add(threading.get_ident())
            run_pipeline(12,1,3,depth,lambda i:bytes([i]),exchange)
            self.assertEqual(got,[bytes([i]) for i in range(12)])
            self.assertEqual(len(owners),1)

    def test_backpressure_and_overlap(self):
        started=threading.Event()
        release=threading.Event()
        got=[]
        def produce(i):
            if i==1:
                self.assertTrue(started.wait(3))
                release.set()
            return bytes([i])
        def exchange(p):
            if p==b"\x00":
                started.set()
                self.assertTrue(release.wait(3))
            got.append(p)
        run_pipeline(3,1,3,2,produce,exchange)
        self.assertEqual(got,[b"\x00",b"\x01",b"\x02"])

    def test_rejects_mutable_and_excess_budget(self):
        with self.assertRaises(ValueError):
            run_pipeline(1,10,20,2,lambda i:b"x"*10,lambda p:None)
        with self.assertRaises(ValueError):
            run_pipeline(1,1,3,2,lambda i:bytearray(1),lambda p:None)

    def test_propagates_exchange_failure(self):
        calls=[]
        def fail(p):
            calls.append(p)
            raise OSError("connection lost")
        with self.assertRaisesRegex(OSError,"connection lost"):
            run_pipeline(4,1,3,2,lambda i:b"x",fail)
        self.assertEqual(calls,[b"x"])

if __name__=="__main__":
    unittest.main()
