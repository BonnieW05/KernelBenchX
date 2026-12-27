"""Offline regression tests for public evaluation paths."""
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "EVAL"), str(ROOT / "data"), str(ROOT)]
from devices import parse_gpus, resolve_gpu
from golden_path import INPUT_COUNTS, require_count
from triton_validator import check_triton_validity
from unified_results import merge_results
from scripts.compare_valid import compare

KERNEL = """from triton import jit as compile_kernel
import triton.language as t
@compile_kernel
def kernel(x):
    t.store(x, t.load(x))
"""


class ReleaseTests(unittest.TestCase):
    def test_device_ordinals(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,2"):
            self.assertEqual(list(map(resolve_gpu, parse_gpus("[0,1]"))), ["1", "2"])
            for bad in ("", "-1", "0,0", "2", "1,"):
                with self.assertRaises(ValueError):
                    parse_gpus(bad)

    def test_helper_instance(self):
        for method in ("run", "run_kernel", "unused"):
            src = KERNEL + f"""
class Runner:
    def {method}(self, x):
        kernel[(1,)](x)
def add(x):
    runner = Runner()
    runner.{method if method != "unused" else "other"}(x)
"""
            self.assertEqual(check_triton_validity(src, task="add")["is_suspect"], method == "unused")

    def test_fixed_kernel_slot(self):
        for table in ("[kernel]", "(kernel,)"):
            for index in ("0", "-1", "1", "i"):
                with self.subTest(table=table, index=index):
                    src = KERNEL + f"ks = {table}\ndef add(x): ks[{index}][(1,)](x)"
                    result = check_triton_validity(src, task="add")
                    self.assertEqual(result["is_suspect"], index in ("1", "i"))

    def test_method_does_not_replace_task(self):
        for good in (True, False):
            launch, idle = "kernel[(1,)](x)", "return x"
            top, method = (launch, idle) if good else (idle, launch)
            src = KERNEL + f"def add(x): {top}\nclass Helper:\n    def add(self, x): {method}"
            self.assertEqual(check_triton_validity(src, task="add")["is_suspect"], not good)

    def test_optimizer_method_scope(self):
        src = KERNEL + """
class Adam:
    def step(self): self.launch()
    def launch(self): kernel[(1,)](self.x)
class Unrelated:
    def launch(self): pass
    def step(self): pass
"""
        self.assertFalse(check_triton_validity(src, task="Adam")["is_suspect"])

    def test_annotated_entry(self):
        src = KERNEL + "def impl(x): kernel[(1,)](x)\nadd: object = impl"
        self.assertFalse(check_triton_validity(src, task="add")["is_suspect"])
        self.assertTrue(check_triton_validity(KERNEL + "def impl(x): kernel[(1,)](x)\nadd: object",
                                              task="add")["is_suspect"])

    def test_hidden_launch(self):
        src = KERNEL + "def unused(x): kernel[grid](x)\ndef mean(x): return x"
        self.assertTrue(check_triton_validity(src, task="mean")["is_suspect"])
        src = KERNEL + "def mean(x): return functions[0](x)"
        self.assertTrue(check_triton_validity(src, task="mean")["is_suspect"])

    def test_launcher_and_optimizer(self):
        src = KERNEL + """
def launch(fn, x): fn[(1,)](x)
class Opt:
    def step(self): launch(kernel, self.x)
def Adam(x): return Opt(x)
"""
        self.assertFalse(check_triton_validity(src, task="Adam")["is_suspect"])

    def test_svd_and_precision(self):
        src = KERNEL + """
from torch.linalg import svd as fallback
def svd(x):
    result = fallback(x)
    kernel[grid](x)
    return result
"""
        self.assertIn("torch_target_fallback:torch.linalg.svd",
                      check_triton_validity(src, task="svd")["flags"])
        for kw in ("input_precision='tf32'", "allow_tf32=True"):
            src = KERNEL.replace("t.load(x)", f"t.dot(x, x, {kw})") + "def mm(x): kernel[grid](x)"
            self.assertIn("explicit_tf32", check_triton_validity(src, task="mm")["flags"])

    def test_published_grid(self):
        tasks = json.loads((ROOT / "data/kernelbenchx_v1.json").read_text())
        self.assertEqual(set(INPUT_COUNTS), {Path(r["file"]).stem for r in tasks})
        self.assertEqual(sum(INPUT_COUNTS.values()), 2230)
        with self.assertRaises(ValueError):
            require_count("matmul", [{"expected": 1}])

    def test_duplicate_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "calls"
            path.write_text("\n".join(json.dumps(dict(file=f, ok=True))
                                      for f in ["mean.py", "Reduce/mean.py"]))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                merge_results(path, None, None, None, str(path.parent / "metrics.json"))

    def test_jsonl_fences_and_duplicates(self):
        cli = importlib.import_module("0_call_acc")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub.jsonl"
            row = json.dumps(dict(file="Reduce/mean.py", predict="```\npass\n```"))
            path.write_text(row + "\n\n" + row)
            self.assertEqual(cli.get_codes_for_test(str(path))[0][0][0], "pass")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                cli.call_4folder(tmp, str(path.parent / "out"), [0])

    def test_prediction_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(2)]
            for i, path in enumerate(paths):
                path.write_text(json.dumps({"Reduce/mean.py": {"code": str(i)}}))
            with self.assertRaisesRegex(ValueError, "Different predictions"):
                compare(paths, same_predictions=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_binomial_mask(self):
        import torch
        from kernelbenchx.Math.bitwise_and_binomial import bitwise_and_binomial
        x = torch.tensor([3, 7, 15])
        y = torch.tensor([1, 2, 8])
        count = torch.tensor([10., 20., 30.])
        result = bitwise_and_binomial(x, y, count, probs=torch.ones(3))
        torch.testing.assert_close(result, torch.tensor([10., 40., 240.]))
        logits = torch.zeros(3)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            result = bitwise_and_binomial(x, y, count, logits=logits)
            torch.manual_seed(13)
            expected = torch.distributions.Binomial(count, logits=logits).sample() * (x & y)
            torch.testing.assert_close(result, expected)
