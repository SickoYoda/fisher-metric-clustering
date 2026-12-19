import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from main import demo, fit


class ClusteringTests(unittest.TestCase):
    def test_empty_singletons_and_exact_duplicates(self):
        self.assertEqual(fit([]).labels,())
        self.assertEqual(fit([(1,2)]).labels,(-1,))
        result=fit([(1,2),(1,2),(1,2)],relax_steps=3)
        self.assertEqual(result.labels,(0,0,0))
        self.assertEqual(result.sizes,(3,))
        self.assertEqual(result.centroids,((1.,2.),))
        self.assertEqual(result.relaxed_normalized,((0.,0.),)*3)

    def test_permutation_and_tied_border_are_deterministic(self):
        points=[(0,0),(1.8,0),(3.6,0),(12,0),(13,0),(40,0)]
        original=dict(zip(points,fit(points,radius=.055).labels))
        for rows in itertools.permutations(points):
            self.assertEqual(dict(zip(rows,fit(rows,radius=.055).labels)),original)
        # Two groups each have three core samples, while the middle point can
        # reach one representative from either side without itself becoming core.
        p=[(0,0),(0,1),(0,-1),(1,0),(4,0),(5,0),(5,1),(5,-1),(2.5,0)]
        a=fit(p,radius=.31,min_samples=4)
        b=fit(list(reversed(p)),radius=.31,min_samples=4)
        self.assertEqual(a.labels,b.labels[::-1])
        self.assertEqual(a.sizes,(5,4))

    def test_same_groups_across_units_and_translation(self):
        for scale in (0.25,1,10,100):
            x=[(scale*p+17,-8) for p in [0,1,20,21]]
            self.assertEqual(fit(x).labels,(0,0,1,1))

    def test_relaxation_is_bounded_and_does_not_relabel(self):
        points=[(0,0),(1e-6,0),(1,0),(1,0),(20,0)]
        start=fit(points,radius=.1)
        zero=fit(points,radius=.1,relax_steps=0)
        end=fit(points,radius=.1,relax_steps=20)
        self.assertEqual(start,zero)
        self.assertEqual(start.labels,end.labels)
        self.assertEqual(start.centroids,end.centroids)
        self.assertIsNone(start.relaxed_normalized)
        self.assertTrue(all(math.isfinite(v) for row in end.relaxed_normalized for v in row))
        self.assertEqual(start.labels[4],-1)
        self.assertEqual(end.relaxed_normalized[4],(1.0,0.0))
        expected=sum(p[0]/20 for p in points[:4])/4
        observed=sum(p[0] for p in end.relaxed_normalized[:4])/4
        self.assertAlmostEqual(expected,observed,places=12)
        self.assertNotEqual(end.relaxed_normalized[0],(0.,0.))

    def test_numeric_extremes_finite_and_bad_values_rejected(self):
        rows=[(-1.7e308,0),(-1.7e308,0),(1.7e308,0),(1.7e308,0)]
        self.assertEqual(fit(rows,radius=0).centroids,((-1.7e308,0.),(1.7e308,0.)))
        for pts,kw in [([(math.nan,0)],{}), ([(1,)],{}), ([(1,2)],{"radius":math.inf}),
                       ([(1,2)],{"min_samples":True}), ([(1,2)],{"relax_steps":101})]:
            with self.assertRaises(ValueError):
                fit(pts,**kw)

    def test_bounded_work_budget(self):
        with self.assertRaisesRegex(ValueError,"at most"):
            fit(itertools.repeat((0,0),2001))
        with self.assertRaisesRegex(ValueError,"work limit"):
            fit(((i,0) for i in range(400)),radius=1,relax_steps=100)

    def test_two_crescents_and_demo_reproducible(self):
        p=demo(42)
        result=fit(p)
        self.assertEqual(result.sizes,(50,50))
        self.assertEqual(len(set(result.labels[:50])),1)
        self.assertEqual(len(set(result.labels[50:])),1)
        self.assertNotEqual(result.labels[0],result.labels[-1])
        self.assertEqual(result,fit(demo(42)))

    def test_original_centroid(self):
        self.assertEqual(fit([(0,0),(1,0)]).centroids,((0.5,0.),))

    def test_cli_csv_and_noninteractive_demo(self):
        py=[sys.executable,str(Path(__file__).with_name("main.py"))]
        with tempfile.TemporaryDirectory() as folder:
            csv=Path(folder)/"points.csv"
            csv.write_text("x,y\n0,0\n1,0\n20,0\n21,0\n",encoding="utf-8")
            good=subprocess.run([*py,str(csv)],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=5)
            self.assertEqual(good.returncode,0,good.stderr)
            self.assertEqual(json.loads(good.stdout)["labels"],[0,0,1,1])
            csv.write_text("x,y\nwrong,0\n")
            bad=subprocess.run([*py,str(csv)],stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=5)
            self.assertEqual(bad.returncode,2,bad.stderr)
            self.assertIn("invalid number",bad.stderr)
        default=subprocess.run(py,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=5)
        self.assertEqual(default.returncode,0,default.stderr)
        self.assertEqual(len(json.loads(default.stdout)["labels"]),100)


if __name__=="__main__":
    unittest.main()
