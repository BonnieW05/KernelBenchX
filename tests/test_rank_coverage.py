"""Exercise actual performance templates on CPU without importing Triton."""
import ast
import math
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(torch is not None, "requires PyTorch")
class RankCoverage(unittest.TestCase):
    def test_extra_shapes(self):
        original = dict(argmax=17, mean=16, sum=16, AdamW=17, index_fill_=12,
                        fftn=12, fused_hardshrink_dropout=16)
        for name, count in original.items():
            with self.subTest(name=name):
                path = ROOT / "metrics/golden_metrics" / (name + "_perf.py")
                ref, = (ROOT / "data/kernelbenchx").glob("*/" + name + ".py")
                ns = dict(torch=torch, math=math, Performance_Metrics=object)
                exec(ref.read_text().split("#" * 146)[0], ns)
                tree = ast.parse(path.read_text())
                cls, = [n for n in tree.body if isinstance(n, ast.ClassDef)]
                code = ast.unparse(cls).replace("'cuda'", "'cpu'").replace(".cuda()", ".cpu()")
                exec(code, ns)
                template = ns["performance_metrics"]
                op = object.__new__(template)
                op.dtype = torch.float32
                op.dim = 0 if name != "fftn" else None
                op.s = op.norm = None
                with torch.device("meta"):
                    op.get_input_tensors()
                ranks = [2, 3] if name in ("mean", "argmax", "sum") else [2]
                self.assertEqual(len(op.input_tensors), count + len(ranks))
                for size, rank in zip(op.input_tensors[count:], ranks):
                    if isinstance(size, torch.Tensor):
                        size = torch.rand(size.shape)
                    inp = op.to_cuda(size)
                    x = inp[1] if name == "index_fill_" else inp[0] if name == "AdamW" else inp
                    self.assertEqual(x.ndim, rank)
                    result = op.call_op(inp)
                    if name in ("mean", "argmax", "sum"):
                        self.assertEqual(result.shape, x.shape[1:])
                        nbytes = x.nbytes + result.nbytes
                        self.assertAlmostEqual(op.get_gbps(inp, 1), nbytes / 1e6)
                    if name == "index_fill_":
                        self.assertTrue((x[inp[2]] == 1).all())
                        self.assertAlmostEqual(op.get_gbps(inp, 1), 512 * (8 + 4096) / 1e6)
                    self.assertGreater(op.get_tflops(inp, 1), 0)
