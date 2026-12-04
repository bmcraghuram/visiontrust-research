import unittest
from app.evidence_dashboard import load_report, effect_rows, render, table, FILES
class EvidenceTests(unittest.TestCase):
    def test_report(self):
        r=load_report()
        self.assertEqual(r["status"],"completed")
        self.assertEqual(r["new_trials"],27)
        self.assertEqual(r["unique_training_images"],2480)
        self.assertTrue(r["audit_passed"])
    def test_reproduction(self):
        r=load_report()
        self.assertEqual({x["seed"] for x in r["master_reproduction"]},{21,42,123})
        self.assertTrue(all(x["passed"] and x["mean_abs"]<0.005 for x in r["master_reproduction"]))
        self.assertTrue(r["advanced_reproduction"]["passed"])
    def test_effects(self):
        rows=effect_rows(load_report())
        self.assertEqual(len(rows),12)
        self.assertEqual({r["training_n"] for r in rows},{1000,2000,2480})
        self.assertTrue(all(float(r["95% CI low (pp)"])<=float(r["IoU delta (pp)"])<=float(r["95% CI high (pp)"]) for r in rows))
    def test_views(self):
        for view in ["Overview","Matched controls",*FILES]:
            self.assertIn("VisionTrust",render(view))
        self.assertIn("No matching records",render("Benchmark",query="___absent___"))
    def test_html_escape(self):
        self.assertNotIn("<script>",table([{"x":"<script>"}]))
        self.assertIn("&lt;script&gt;",table([{"x":"<script>"}]))
if __name__=="__main__":
    unittest.main()
