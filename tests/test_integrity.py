"""CPU-only regression coverage for the benchmark contract."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "EVAL"))
sys.path.insert(0, str(ROOT / "utils"))
import golden_path
from golden_path import config
import unified_results
from scripts.audit_golden import audit

eff = importlib.import_module("2_efficiency")
ENV = {
    "schema": config.SCHEMA_VERSION,
    "seed": 0,
    "tf32_matmul": False,
    "tf32_cudnn": False,
    "triton_f32_default": "ieee",
    "machine": "5090",
    "gpu": "NVIDIA GeForce RTX 5090",
    "compute_capability": "12.0",
    "sm_count": 170,
    "total_memory_mib": 32607,
    "torch": "2.15.0+cu128",
    "cuda_build": "12.8",
    "triton": "3.8.0",
    "warmup_ms": config.WARMUP_MS,
    "rep_ms": config.REP_MS,
    "statistic": "median",
}


def rows(count=2, ms=1, task="mean", sig=None):
    return [
        dict(
            index=i,
            expected=count,
            ok=True,
            environment=ENV,
            template=config.template_hash(task),
            signature=sig if sig is not None else {"shape": [1024], "dtype": "torch.float32", "stride": [1], "idx": i},
            input_size=i,
            ms=ms,
            TFLOPS=0,
            **{"GB/s": 10},
        )
        for i in range(count)
    ]


class TestContract(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.root / "5090"
        self.gen = self.root / "gen"
        self.gen.mkdir()
        (self.root / "perf_scripts").mkdir()
        (self.root / "perf_scripts/mean.py").write_text(
            "@triton.jit()\ndef _mean_k(x): return tl.load(x)\n"
            "def mean(x): return _mean_k[(1,)](x)\n"
        )
        golden_path.check_metadata(self.ref, ENV, create=True)
        self.devices = patch.dict(
            os.environ,
            {
                "KERNELBENCHX_GOLDEN_RESULTS_DIR": str(self.ref),
                "KERNELBENCHX_GOLDEN_MACHINE": "",
            },
        )
        # The synthetic fixtures use two mean inputs, unlike the published grid.
        grid = patch.dict(golden_path.INPUT_COUNTS, {"mean": 2})
        grid.start()
        self.addCleanup(grid.stop)
        self.devices.start()
        self.addCleanup(self.devices.stop)

    def test_devices(self):
        for gpu in ["4090", "5090", "A100", "L20", "H20", "H800"]:
            self.assertEqual(config.machine("NVIDIA " + gpu + " PCIe"), gpu.lower())
        with self.assertRaises(ValueError):
            config.machine("NVIDIA H100")
        config.require_protocol(ENV)
        with self.assertRaises(ValueError):
            config.require_protocol(dict(ENV, triton_f32_default="tf32"))
        with self.assertRaises(ValueError):
            config.require_protocol(dict(ENV, total_memory_mib=0))
        os.environ["KERNELBENCHX_GOLDEN_MACHINE"] = "l20"
        with self.assertRaises(ValueError):
            golden_path.resolve_golden_results_dir(ENV)

    def test_legacy_isolation(self):
        os.environ["KERNELBENCHX_GOLDEN_RESULTS_DIR"] = str(ROOT / "metrics/golden_results/5090")
        with self.assertRaises(ValueError):
            golden_path.resolve_golden_results_dir(ENV)
        with self.assertRaises(ValueError):
            config.validate([{"ms": 1}], "mean", ENV)

    def test_metadata(self):
        golden_path.check_metadata(self.ref, ENV)
        with self.assertRaises(ValueError):
            golden_path.check_metadata(self.ref, ENV, create=True)
        with self.assertRaises(ValueError):
            golden_path.check_metadata(self.ref, dict(ENV, rep_ms=100))
        # Different VRAM sub-models (e.g. A100 40GB vs 80GB) must not share baselines
        with self.assertRaises(ValueError):
            golden_path.check_metadata(self.ref, dict(ENV, total_memory_mib=81920))

    def test_missing_cases(self):
        for a, b in [(9, 16), (8, 9), (0, 0)]:
            with self.assertRaises(ValueError):
                config.validate_pair(rows(a), rows(b), "mean", ENV)
        with self.assertRaises(ValueError):
            config.validate_pair(rows()[:1], rows()[:1], "mean", ENV)

    def test_invalid_measurements(self):
        for key, value in [
            ("index", 1),
            ("ok", False),
            ("ms", 0),
            ("ms", -1),
            ("ms", float("inf")),
            ("GB/s", float("nan")),
            ("signature", {"dtype": "int8"}),
            ("input_size", [2]),
            ("environment", dict(ENV, gpu="L20")),
            ("template", "stale"),
        ]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                gen = rows()
                gen[0][key] = value
                config.validate_pair(gen, rows(), "mean", ENV)

    def test_nested_input(self):
        class Tensor:
            shape = (2, 3)
            dtype = "float16"

            def stride(self):
                return (3, 1)

        a = config.signature(([Tensor()], 2), Tensor)
        self.assertNotEqual(a, config.signature(([Tensor()], 3), Tensor))
        Tensor.dtype = "float32"
        self.assertNotEqual(a, config.signature(([Tensor()], 2), Tensor))

    def test_audit_and_strict_mode(self):
        for folder in [self.gen, self.ref]:
            (folder / "mean.json").write_text(json.dumps(rows()))
        self.assertEqual(audit(self.root)["5090/gen"]["identical"], 1)
        strict_report = audit(self.ref, strict=True)
        self.assertEqual(strict_report["5090"]["invalid"], {})
        self.assertEqual(len(strict_report["5090"]["missing"]), 175)

    def pipeline(self, gen, correct=True, compiled=True):
        (self.gen / "mean.json").write_text(json.dumps(gen))
        (self.ref / "mean.json").write_text(json.dumps(rows(ms=2)))
        call, exe, result, out = [self.root / n for n in ("call", "exe", "eff", "metrics.json")]
        call.write_text(json.dumps(dict(file="Reduce/mean.py", ok=compiled)))
        exe.write_text(json.dumps(dict(file="mean.py", ok=correct)))
        with patch.object(config, "environment", return_value=ENV):
            eff.statis(str(self.gen), str(result))
        unified_results.merge_results(str(call), str(exe), str(result), str(self.gen), str(out))
        return json.loads(out.read_text())["Reduce/mean.py"]

    def test_full_pipeline(self):
        item = self.pipeline(rows())
        self.assertTrue(item["perf_ok"])
        self.assertEqual(item["speedup"], 2)
        self.assertEqual(item["shape_geomean_speedup"], 2)
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(summary["avg_speedup_global"], 2)
        self.assertEqual(summary["median_speedup_valid"], 2.0)
        self.assertIn("1.0", summary["fast_p"])

    def test_offline_reanalysis_and_dot_gen_folder(self):
        (self.gen / "mean.json").write_text(json.dumps(rows(ms=1)))
        (self.ref / "mean.json").write_text(json.dumps(rows(ms=4)))
        old_cwd = os.getcwd()
        try:
            os.chdir(self.gen)
            res = eff.statis(".", offline_ref=str(self.ref))
        finally:
            os.chdir(old_cwd)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0]["ok"], res[0])
        self.assertAlmostEqual(res[0]["speedup"], 4.0)

    def test_invalid_task_excluded(self):
        for kwargs in [dict(correct=False), dict(compiled=False)]:
            self.assertFalse(self.pipeline(rows(), **kwargs)["perf_ok"])
        self.assertTrue(self.pipeline(rows(ms=9999))["perf_ok"])
        self.assertFalse(self.pipeline(rows(1))["perf_ok"])

    def test_runner_captures_failure(self):
        fake = MagicMock()
        fake.Tensor = bytes
        fake.cuda.is_available.return_value = False
        with patch.dict(
            sys.modules,
            {"torch": fake, "triton": MagicMock(), "triton.language": MagicMock()},
        ):
            runner = importlib.import_module("performance_utils").Performance_Metrics("mean")
        runner.input_tensors = [0, 1]
        runner.to_cuda = lambda x: x
        runner.get_runtime = MagicMock(side_effect=[1, RuntimeError("out of memory")])
        runner.get_gbps = runner.get_tflops = lambda x, t: 1
        with patch.dict(os.environ, KERNELBENCHX_RESULTS_PATH=str(self.gen)), patch.object(
            config, "environment", return_value=ENV
        ):
            runner.run_benchmark()
        measured = json.loads((self.gen / "mean.json").read_text())
        self.assertEqual(measured[1]["error"], "out of memory")
        item = self.pipeline(measured)
        self.assertFalse(item["perf_ok"])
        self.assertEqual(item["failed_inputs"], 1)
        # Per-shape performance rows must be retained for failure diagnostics
        self.assertEqual(len(item["performance"]), 2)

    def test_resume(self):
        import run_missing_benchmarks as cli

        path = self.ref / "mean.json"
        with patch.object(config, "environment", return_value=ENV), patch.object(
            cli, "TARGET_BENCHMARKS", ("mean",)
        ), patch.object(sys, "argv", ["generate", "--maintenance", "--missing-only"]), patch.object(
            cli.subprocess, "run"
        ) as run:
            path.write_text(json.dumps(rows()))
            cli.main()
            run.assert_not_called()
            path.write_text(json.dumps(rows()[:1]))
            run.return_value.returncode = 0
            with self.assertRaises(SystemExit):
                cli.main()
            run.assert_called_once()
            self.assertFalse(path.exists())

    def test_templates(self):
        from run_bench.write_file import write_file

        task_dir = ROOT / "data/kernelbenchx"
        templates = self.root / "templates"
        with patch.dict(
            os.environ,
            KERNELBENCHX_SCRIPT_DIR=str(templates),
            KERNELBENCHX_LOG_DIR=str(self.root / "logs"),
        ):
            write_file(str(task_dir), str(self.root / "generated"))
        tasks = json.loads((ROOT / "data/kernelbenchx_v1.json").read_text())
        self.assertEqual(len(tasks), 176)
        for item in tasks:
            name = Path(item["file"]).stem
            code = (templates / (name + "_perf.py")).read_text()
            compile(code, name, "exec")
            self.assertIn("op_perf.get_do_bench_config()", code)
            self.assertNotIn("from kernelbenchx.", code)
            self.assertTrue(config.template_hash(name))

    def test_validator(self):
        from triton_validator import check_triton_validity

        code = "@triton.jit(debug=True)\ndef f(x): return tl.extra.cuda.libdevice.exp(x)"
        checked = check_triton_validity(code, 30)
        self.assertFalse(checked["is_suspect"])
        self.assertIn("extreme_speedup", checked["flags"])
        self.assertTrue(check_triton_validity("def f(x): return torch.sin(x)")["is_suspect"])
        # Empty @triton.jit + pure PyTorch fallback must be rejected
        empty_jit = "@triton.jit\ndef _dummy(x):\n    pass\ndef f(x):\n    return torch.sin(x)\n"
        self.assertTrue(check_triton_validity(empty_jit)["is_suspect"])
        # Unlaunched @triton.jit + pure PyTorch fallback must be rejected
        unlaunched = (
            "@triton.jit\ndef _dummy(p):\n    tl.store(p, tl.load(p))\n"
            "def f(x):\n    return torch.sin(x)\n"
        )
        res_unlaunched = check_triton_validity(unlaunched)
        self.assertTrue(res_unlaunched["is_suspect"])
        self.assertIn("unlaunched_triton_kernel", res_unlaunched["flags"])
        # Dead `if False:` launch must also be rejected
        dead_launch = (
            "@triton.jit\ndef _dummy(p):\n    tl.store(p, tl.load(p))\n"
            "def f(x):\n    if False:\n        _dummy[(1,)](x)\n    return torch.sin(x)\n"
        )
        self.assertTrue(check_triton_validity(dead_launch)["is_suspect"])

    def test_optimizer_contracts_and_dtype_extraction(self):
        from correction_utils import impl_must_export_kernel

        ok_cls, msg_cls = impl_must_export_kernel("class Adam:\n    def __init__(self, p): pass\n", "Adam")
        self.assertTrue(ok_cls, msg_cls)
        tasks = {t["file"]: t for t in json.loads((ROOT / "data/kernelbenchx_v1.json").read_text())}
        self.assertEqual(tasks["Optimizer/SGD.py"]["name"], "sgd_step")
        self.assertIn("sgd_step(param, grad", tasks["Optimizer/SGD.py"]["func_inputs"])
        # Verify signature-based dtype extraction
        fp16_rows = rows(sig={"tuple": [{"shape": [64, 64], "dtype": "torch.float16", "stride": [64, 1]}]})
        self.assertEqual(eff._extract_dtype_from_rows(fp16_rows, "matmul.json"), "float16")
        self.assertEqual(eff._extract_dtype_from_rows(fp16_rows, "matmul_w8a8.json"), "w8a8")

    def test_separate_summary(self):
        self.pipeline(rows())
        output = self.root / "custom.json"
        unified_results.merge_results(
            *(str(self.root / n) for n in ("call", "exe", "eff", "gen")), str(output)
        )
        self.assertIn("Reduce/mean.py", json.loads(output.read_text()))
        summary = json.loads((self.root / "summary.json").read_text())
        self.assertEqual(summary["fast_1"], 1 / 176)
        self.assertEqual(summary["geomean_speedup_valid"], 2)
        self.assertEqual(len(summary["manifest_missing"]), 175)

    def test_partial_copy(self):
        for folder in [self.gen, self.ref]:
            data = rows(16)
            data[-1]["ms"] = 2 if folder == self.ref else 1
            (folder / "mean.json").write_text(json.dumps(data))
        self.assertEqual(audit(self.root)["5090/gen"]["partial"]["mean"], [15, 16, 16])
        # Also detect 50% copy (8/16 rows) of large >=0.5ms timings
        for folder in [self.gen, self.ref]:
            data = rows(16, ms=2.5)
            for idx in range(8, 16):
                data[idx]["ms"] = (3.5 + idx) if folder == self.ref else (9.5 + idx)
            (folder / "mean.json").write_text(json.dumps(data))
        self.assertEqual(audit(self.root)["5090/gen"]["partial"]["mean"], [8, 16, 16])

    def test_real_worker(self):
        if not importlib.util.find_spec("torch"):
            self.skipTest("requires CPU torch")
        stage = importlib.import_module("1_exe_acc")
        call = importlib.import_module("0_call_acc")
        # Pure PyTorch without @triton.jit must be rejected in Stage 1
        ok_bad, _, _, msg_bad, _ = call.run_script_on_gpu(
            ("def kernel_function(x): return x + 1", False),
            "test_results = sgd_step(2)",
            "SGD.py",
            str(self.root),
            0,
        )
        self.assertFalse(ok_bad)
        self.assertIn("Triton validity", msg_bad)

        # Keep the CPU stub outside the submission. Local fake framework
        # definitions inside a submission are rejected by the source checker.
        stub = self.root / "triton"
        stub.mkdir()
        (stub / "__init__.py").write_text(
            "class jit:\n"
            "    def __init__(self, fn): self.fn = fn\n"
            "    def __getitem__(self, grid): return self.fn\n"
        )
        (stub / "language.py").write_text("def load(x): return x\n")
        path = os.pathsep.join([str(self.root), os.environ.get("PYTHONPATH", "")])
        env = patch.dict(os.environ, PYTHONPATH=path)
        env.start()
        self.addCleanup(env.stop)
        script = (
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\n"
            "def _k(x):\n"
            "    return tl.load(x) + 1\n"
            "def kernel_function(x):\n"
            "    return _k[(1,)](x)\n"
        )
        ok, _, _, msg, _ = call.run_script_on_gpu(
            (script, False), "test_results = sgd_step(2)", "SGD.py", str(self.root), 0
        )
        self.assertTrue(ok, msg)
        ref = self.root / "ref.py"
        ref.write_text("test_results = 3")
        args = str(self.root / "SGD.py"), str(ref), 0
        result = stage.run_with_gpu(*args)
        self.assertTrue(result[0], result[-1])
        candidate = self.root / "SGD.py"
        impl = candidate.read_text().split("#" * 146)[0]
        candidate.write_text(impl + "#" * 146 + "\nimport torch\ntest_results = sgd_step(torch.tensor([1., 2.]))")
        ref.write_text("import torch\ntest_results = torch.tensor([1., 3.])")
        output = self.root / "run with spaces" / "test_failures"
        failed = stage.run_with_gpu(*args, failure_dir=output)
        self.assertFalse(failed[0])
        logs = list(output.glob("SGD_*.json"))
        self.assertEqual(len(logs), 1, failed[-1])
        self.assertTrue(json.loads(logs[0].read_text())["detailed_errors"])
        with patch.dict(os.environ, KERNELBENCHX_EXE_TIMEOUT="0"):
            self.assertFalse(stage.run_with_gpu(*args)[0])

    def test_fixed_templates_and_reference_guards(self):
        for name in ("SGD", "AdamW", "RMSProp", "Lion", "Adam", "index_fill_", "matrix_vector_dot"):
            text = (ROOT / f"metrics/golden_metrics/{name}_perf.py").read_text()
            self.assertNotIn("mem_get_info", text)
            self.assertIn("def make_reset_fn(", text)
        text = (ROOT / "metrics/golden_metrics/fused_gelu_std_perf.py").read_text()
        self.assertNotIn("self.call_op(", text)
        cholesky_ref = (ROOT / "data/kernelbenchx/Fusion/fused_cholesky_solve.py").read_text()
        self.assertIn("torch.linalg.cholesky", cholesky_ref)
        self.assertNotIn("torch.cholesky(", cholesky_ref)
        for p in (ROOT / "data/kernelbenchx").glob("*/*.py"):
            self.assertIn('if __name__ == "__main__":', p.read_text(), str(p))

    def test_collection_script_rejects_stale_artifacts(self):
        stale = self.root / "stale_out"
        stale.mkdir()
        (stale / "results_exe_failed.jsonl").write_text("{}\n")
        inp = self.root / "in.jsonl"
        inp.write_text(json.dumps({"file": "Activation/relu.py", "predict": ""}) + "\n")
        res = subprocess.run(
            ["bash", str(ROOT / "scripts/run_with_collection.sh"), str(inp), str(stale), "0"],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("fresh output directory", res.stderr)

    def test_retry_incomplete_output(self):
        import run_missing_benchmarks as cli

        path = self.ref / "mean.json"

        def partial(*args, **kw):
            path.write_text(json.dumps(rows()[:1]))
            return MagicMock(returncode=0)

        with patch.object(config, "environment", return_value=ENV), patch.object(
            cli, "TARGET_BENCHMARKS", ("mean",)
        ), patch.object(sys, "argv", ["generate", "--maintenance", "--missing-only"]), patch.object(
            cli.subprocess, "run", side_effect=partial
        ):
            with self.assertRaises(SystemExit):
                cli.main()
        self.assertFalse(path.exists())
        self.assertTrue(self.ref.joinpath("mean.json.invalid").exists())

    def test_compare_validates_each_run(self):
        from scripts.compare_valid import compare

        def record(task, env):
            values = rows(count=2, task=task)
            for row in values:
                row["environment"] = env
            return dict(call_ok=True, exe_ok=True, perf_ok=True, input_complete=True,
                        baseline_matched=True, runtime_ms=2, reference_ms=4,
                        speedup=2, performance=values)

        other = dict(ENV, machine="4090", gpu="NVIDIA GeForce RTX 4090",
                     compute_capability="8.9", sm_count=128, total_memory_mib=24564)
        a, b = self.root / "a.json", self.root / "b.json"
        first = {"Reduce/mean.py": record("mean", ENV)}
        a.write_text(json.dumps(first))
        b.write_text(json.dumps({"Reduce/mean.py": record("mean", other)}))
        self.assertEqual(compare([a, b])["common_count"], 1)
        with patch.dict(golden_path.INPUT_COUNTS, {"sum": 2}):
            b.write_text(json.dumps({**first, "Reduce/sum.py": record("sum", other)}))
            with self.assertRaisesRegex(ValueError, "mixed GPU"):
                compare([b])
        b.write_text(json.dumps({"Reduce/mean.py": record("mean", dict(ENV, tf32_matmul=True))}))
        with self.assertRaisesRegex(ValueError, "protocol"):
            compare([b])
        shortened = record("mean", ENV)
        shortened["performance"] = [dict(shortened["performance"][0], expected=1)]
        shortened.update(runtime_ms=1, reference_ms=2)
        b.write_text(json.dumps({"Reduce/mean.py": shortened}))
        with self.assertRaisesRegex(ValueError, "input count"):
            compare([b])

    def test_common_denominator(self):
        from scripts.compare_valid import compare

        first = self.pipeline(rows())
        second = self.pipeline(rows(ms=4))
        paths = [self.root / "a", self.root / "b"]
        for path, item in zip(paths, [first, second]):
            path.write_text(json.dumps({"Reduce/mean.py": item}))
        report = compare(paths)
        self.assertEqual(report["common_count"], 1)
        self.assertEqual(report["runs"][str(paths[1])]["common_geomean"], 0.5)
        self.assertEqual(report["runs"][str(paths[1])]["common_median"], 0.5)
        first["performance"][0]["signature"] = {"int": 3}
        paths[0].write_text(json.dumps({"Reduce/mean.py": first}))
        with self.assertRaises(ValueError):
            compare(paths)
