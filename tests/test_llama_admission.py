import unittest
from engine.llama_admission import Capacity, GIB, admit, PROFILE

class AdmissionTests(unittest.TestCase):
    def test_two_8g_rejected(self):
        self.assertEqual(admit([Capacity("a",8*GIB,0),Capacity("b",8*GIB,0)],"split")["status"],"infeasible_estimate")

    def test_asymmetric_roles(self):
        plan = admit([Capacity("small",8*GIB,2*GIB),Capacity("large",16*GIB,2*GIB)],"split")
        self.assertEqual(plan["assignment"], {"root":"large","worker":"small"})

    def test_same_node_not_used_twice(self):
        self.assertEqual(admit([Capacity("large",32*GIB,0)],"split")["status"],"infeasible_estimate")

    def test_reserve_blocks(self):
        self.assertEqual(admit([Capacity("large",16*GIB,5*GIB)],"single")["status"],"infeasible_estimate")

    def test_margin_rounds_up(self):
        plan=admit([Capacity("a",32*GIB,0)],"single")
        raw=PROFILE["single"]["root"]
        self.assertEqual(plan["required_bytes"]["root"], (raw*120+99)//100)

    def test_exact_budget(self):
        raw=PROFILE["single"]["root"]
        self.assertEqual(admit([Capacity("a",raw,0)],"single",margin_percent=0)["status"],"candidate")
        self.assertEqual(admit([Capacity("a",raw-1,0)],"single",margin_percent=0)["status"],"infeasible_estimate")

    def test_deterministic(self):
        a=Capacity("a",32*GIB,0)
        b=Capacity("b",32*GIB,0)
        self.assertEqual(admit([b,a],"single")["assignment"],{"root":"a"})

    def test_invalid(self):
        for nodes in ([],[Capacity("a",1,2)], [Capacity("a",1,0),Capacity("a",2,0)]):
            with self.assertRaises(ValueError):
                admit(nodes,"single")
        with self.assertRaises(ValueError):
            admit([Capacity("a",32*GIB,0)],"four")
        with self.assertRaises(ValueError):
            admit([Capacity("a",32*GIB,0)],"single",margin_percent=-1)

if __name__ == "__main__":
    unittest.main()
