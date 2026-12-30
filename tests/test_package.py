"""Tests for the platypus package structure (no training): python -m unittest discover -s tests
They need torch and numpy; without them they are skipped."""
import ast
import importlib
import io
import os
import contextlib
import runpy
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
try:
    import torch  # noqa: F401
    import numpy  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch and numpy are needed to import the package")
class Package(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.P = importlib.import_module("platypus")

    def test_every_module_loads(self):
        for m in self.P.MODULES:
            self.assertIn("platypus." + m, sys.modules)

    def test_no_late_tables_remain(self):
        for m in self.P.MODULES:
            mod = sys.modules["platypus." + m]
            self.assertFalse(hasattr(mod, "_LATE"), f"platypus.{m} still defines _LATE")

    def test_imported_names_are_the_defining_objects(self):
        # every function/class/global defined in a module and re-imported elsewhere points to the same object
        for m in self.P.MODULES:
            mod = sys.modules["platypus." + m]
            for n, v in list(mod.__dict__.items()):
                if n.startswith("__"):
                    continue
                def_mod = getattr(v, "__module__", None)
                if def_mod and def_mod in sys.modules and def_mod.startswith("platypus.") and n in sys.modules[def_mod].__dict__:
                    self.assertIs(v, sys.modules[def_mod].__dict__[n], f"platypus.{m}.{n}")

    def test_set_global_reaches_every_holder(self):
        from platypus import common, inference
        from platypus.inference import units, sleep
        old = units._INF_NAME
        try:
            common._set_global("_INF_NAME", "probe")
            self.assertEqual(units._INF_NAME, "probe")
            self.assertEqual(sleep._INF_NAME, "probe")
        finally:
            common._set_global("_INF_NAME", old)
        self.assertTrue(inference)

    def test_main_builds_the_configuration_and_banner(self):
        from platypus import presets
        runner = sys.modules["platypus.runner"]
        got = {}

        def stub(cfg):
            got["cfg"] = cfg
            return {"bpc": 1.0, "forget": 0.0, "post": [1.0], "passes": [], "domains": ["a"], "timing": {}}
        saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("PLATYPUS_") or k == "LAB_OVR"}
        r0, runner.run = runner.run, stub
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                runpy.run_path(os.path.join(ROOT, "platypus", "__main__.py"), run_name="__main__")
        finally:
            runner.run = r0
            os.environ.update(saved)
        text = out.getvalue()
        self.assertIn(presets.BUILD_NAME, text)
        self.assertIn("| overrides " + presets.DEFAULT_LAB_OVR, text)
        self.assertEqual(got["cfg"].inf_mix_dream_src, "jepa-name,jepa-wide,cortex-jepa-name-fam,sequence")


class ReleaseMetadata(unittest.TestCase):
    def test_names_have_no_apostrophes(self):
        with open(os.path.join(ROOT, "platypus", "presets.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in tree.body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("BUILD_NAME", "BASE_NAME"):
                val = ast.literal_eval(n.value)
                self.assertNotIn("'", val)


class MergeOverridesPackage(unittest.TestCase):
    def test_defaults_from_presets(self):
        out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "merge_overrides.py"), os.path.join(ROOT, "platypus")],
                             capture_output=True, text=True, check=True).stdout
        self.assertIn('"n_passes":3', out)


if __name__ == "__main__":
    unittest.main()
