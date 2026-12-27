import os
import argparse
import json
import math
import queue
from concurrent.futures import ThreadPoolExecutor
import re
import runpy
import signal
import subprocess
import tempfile
import threading
from pathlib import Path
import random
from typing import Tuple
import sys

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)
sys.path.append(os.path.join(_EVAL_DIR, "../utils"))
from correction_utils import precision_metric, impl_must_export_kernel
from quantization_checker import check_quantization_task
from triton_validator import check_triton_validity

try:
    from code_quality import analyze_code_quality
    QUALITY_AVAILABLE = True
except ImportError:
    QUALITY_AVAILABLE = False

_REPO_DIR = os.path.normpath(os.path.join(_EVAL_DIR, ".."))
_METADATA_PATH = os.path.join(_REPO_DIR, "data", "kernelbenchx_v1.json")

gold_folder = os.path.join(_REPO_DIR, "data", "kernelbenchx")


from devices import parse_gpus as _parse_gpus_arg, resolve_gpu as _resolve_visible_gpu


def build_file_map():
    """Construct filename-to-category-path mapping table from metadata."""
    metadata = json.loads(open(_METADATA_PATH, 'r', encoding='utf-8').read())
    return {os.path.basename(item["file"]): item["file"] for item in metadata}

def load_precision_thresholds():
    """Load precision thresholds for each file from metadata."""
    metadata = json.loads(open(_METADATA_PATH, 'r', encoding='utf-8').read())
    thresholds = {}
    for item in metadata:
        filename = os.path.basename(item["file"])
        if "precision_thresholds" in item:
            thresholds[filename] = item["precision_thresholds"]
    return thresholds

def _get_tensor_stats(t, other=None):
    import torch
    n = t.numel()
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "has_nan": False, "has_inf": False}
    flat = t.detach().float().cpu().flatten()
    result = {
        "mean": flat.mean().item(),
        "std": flat.std().item() if n > 1 else 0.0,
        "min": flat.min().item(),
        "max": flat.max().item(),
        "has_nan": torch.isnan(t).any().item(),
        "has_inf": torch.isinf(t).any().item(),
    }
    if n < 1000:
        result["data"] = flat.tolist()
    else:
        k = 32
        result["head"] = flat[:k].tolist()
        result["tail"] = flat[-k:].tolist()
        if other is not None:
            other_flat = other.detach().float().cpu().flatten()
            if other_flat.numel() == n:
                top_idx = (flat - other_flat).abs().topk(k).indices
                result["max_error_indices"] = top_idx.tolist()
                result["max_error_llm"] = flat[top_idx].tolist()
                result["max_error_gold"] = other_flat[top_idx].tolist()
    return result

def _build_error_info(v1, v2, key_path, threshold_info, metrics):
    """Build detailed error information for logging."""
    error_info = {
        "key_path": key_path,
        "shape": tuple(v1.shape),
        "dtype": str(v1.dtype),
        "metrics": metrics,
        "llm_stats": _get_tensor_stats(v1, v2),
        "gold_stats": _get_tensor_stats(v2),
    }
    error_info.update(threshold_info)
    return error_info

def compare_python_files(file1, file2, precision_thresholds_map=None, *, failure_dir=None):
    """
    Compare the results of two Python files.

    The expected contract for benchmark test files is that they set a top-level
    variable named `test_results`, usually a dict whose values are torch.Tensors.

    To make random tests reproducible, we seed torch RNG before each file run.
    """
    error_details = []  # Collect detailed error information
    filename = os.path.basename(file1)
    custom_threshold = (precision_thresholds_map or {}).get(filename, None)
    
    def _seed_all(seed: int) -> None:
        os.environ["TRITON_F32_DEFAULT"] = "ieee"
        random.seed(seed)
        try:
            import torch
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    def _default_tol(dtype) -> Tuple[float, float]:
        import torch
        if dtype in (torch.float16, torch.bfloat16):
            return 5e-3, 5e-3
        if dtype in (torch.float32, torch.float64):
            return 1e-5, 1e-5
        return 0.0, 0.0

    def _default_numpy_tol(dtype) -> Tuple[float, float]:
        import numpy as np
        dtype = np.dtype(dtype)
        if dtype == np.dtype(np.float16):
            return 5e-3, 5e-3
        if dtype in (np.dtype(np.float32), np.dtype(np.float64)):
            return 1e-5, 1e-5
        return 0.0, 0.0

    def _compare_values(v1, v2, key_path: str) -> None:
        import torch
        import numpy as np
        if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
            if v1.shape != v2.shape:
                raise AssertionError(f"shape mismatch at {key_path}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            if v1.dtype != v2.dtype:
                raise AssertionError(f"dtype mismatch at {key_path}: {v1.dtype} vs {v2.dtype}")
            
            # Use custom thresholds if provided; otherwise fall back to default tolerances.
            if custom_threshold:
                metrics = precision_metric(v1, v2)
                passed = (metrics["cosine_sim"] >= custom_threshold.get("cosine_sim", 0.99) and
                         metrics["l1_relative"] <= custom_threshold.get("l1_relative", 0.01) and
                         metrics["rmse"] <= custom_threshold.get("rmse", 0.01))
                if not passed:
                    error_details.append(_build_error_info(v1, v2, key_path, {"custom_threshold": custom_threshold}, metrics))
                    raise AssertionError(f"Precision threshold not met at {key_path}: {metrics}")
            else:
                rtol, atol = _default_tol(v1.dtype)
                try:
                    torch.testing.assert_close(v1, v2, rtol=rtol, atol=atol, equal_nan=True)
                except AssertionError as e:
                    metrics = precision_metric(v1, v2)
                    threshold_info = {"rtol": rtol, "atol": atol, "original_error": str(e)}
                    error_details.append(_build_error_info(v1, v2, key_path, threshold_info, metrics))
                    raise
            return
        if isinstance(v1, (list, tuple)) and isinstance(v2, (list, tuple)):
            if len(v1) != len(v2):
                raise AssertionError(f"length mismatch at {key_path}: {len(v1)} vs {len(v2)}")
            for i, (a, b) in enumerate(zip(v1, v2)):
                _compare_values(a, b, f"{key_path}[{i}]")
            return
        if isinstance(v1, dict) and isinstance(v2, dict):
            k1, k2 = set(v1.keys()), set(v2.keys())
            if k1 != k2:
                raise AssertionError(f"dict keys mismatch at {key_path}: {sorted(k1)} vs {sorted(k2)}")
            for k in sorted(k1):
                _compare_values(v1[k], v2[k], f"{key_path}.{k}")
            return

        if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
            if not (isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray)):
                raise AssertionError(f"type mismatch at {key_path}: {type(v1).__name__} vs {type(v2).__name__}")
            if v1.shape != v2.shape:
                raise AssertionError(f"shape mismatch at {key_path}: {tuple(v1.shape)} vs {tuple(v2.shape)}")
            if v1.dtype != v2.dtype:
                raise AssertionError(f"dtype mismatch at {key_path}: {v1.dtype} vs {v2.dtype}")

            rtol, atol = _default_numpy_tol(v1.dtype)
            if rtol or atol:
                try:
                    np.testing.assert_allclose(v1, v2, rtol=rtol, atol=atol, equal_nan=True)
                except AssertionError as e:
                    raise AssertionError(f"ndarray mismatch at {key_path}: {e}") from e
            elif not np.array_equal(v1, v2, equal_nan=True):
                raise AssertionError(
                    f"ndarray mismatch at {key_path}: shape={tuple(v1.shape)} dtype={v1.dtype}"
                )
            return

        if isinstance(v1, (int, float, complex, np.number)) or isinstance(v2, (int, float, complex, np.number)):
            a1 = np.asarray(v1)
            a2 = np.asarray(v2)
            if a1.shape == () and a2.shape == () and np.issubdtype(a1.dtype, np.number) and np.issubdtype(a2.dtype, np.number):
                if (
                    isinstance(v1, float) and isinstance(v2, float)
                    and math.isnan(v1) and math.isnan(v2)
                ):
                    return
                result_dtype = np.result_type(a1.dtype, a2.dtype)
                rtol, atol = _default_numpy_tol(result_dtype)
                try:
                    if rtol or atol:
                        np.testing.assert_allclose(a1, a2, rtol=rtol, atol=atol, equal_nan=True)
                    elif not np.array_equal(a1, a2, equal_nan=True):
                        raise AssertionError(f"scalar mismatch at {key_path}: {v1!r} vs {v2!r}")
                except AssertionError as e:
                    raise AssertionError(f"scalar mismatch at {key_path}: {e}") from e
                return

        if v1 != v2:
            raise AssertionError(f"value mismatch at {key_path}: {v1!r} vs {v2!r}")

    seed = int(os.environ.get("KERNELBENCHX_SEED", "0"))
    code = open(file1, 'r', encoding='utf-8').read()
    filename = os.path.basename(file1)
    stem = os.path.splitext(filename)[0]
    impl = code.split("#" * 146)[0] if "#" * 146 in code else code
    ok_e, msg_e = impl_must_export_kernel(impl, stem)
    if not ok_e:
        print(f"[compare_python_files] FAIL {filename}: {msg_e}", flush=True)
        return False, filename, code, msg_e

    file_map = build_file_map()
    is_quant_valid, quant_msg = check_quantization_task(impl, file_map.get(filename, filename))
    if not is_quant_valid:
        msg_q = f"Quantization check failed: {quant_msg}"
        print(f"[compare_python_files] FAIL {filename}: {msg_q}", flush=True)
        return False, filename, code, msg_q

    validity = check_triton_validity(impl, task=stem)
    if validity.get("is_suspect"):
        msg_v = f"Triton validity check failed: {validity.get('flags', [])}"
        print(f"[compare_python_files] FAIL {filename}: {msg_v}", flush=True)
        return False, filename, code, msg_v

    try:
        _seed_all(seed)
        g1 = runpy.run_path(file1, run_name="__main__")
        r1 = g1.get("test_results", None)

        _seed_all(seed)
        g2 = runpy.run_path(file2, run_name="__main__")
        r2 = g2.get("test_results", None)

        if r1 is None or r2 is None:
            raise AssertionError("missing `test_results` in one or both files")

        _compare_values(r1, r2, "test_results")
        return True, file1.split("/")[-1], code, ""
    except Exception as e:
        filename = file1.split("/")[-1]
        print(f"[compare_python_files] FAIL {filename}: {e}", flush=True)
        
        # Diagnostic writes must never mask the comparison failure.
        if error_details and failure_dir is not None:
            try:
                Path(failure_dir).mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=failure_dir, delete=False,
                    prefix=Path(filename).stem + "_", suffix=".json",
                ) as log:
                    json.dump({"filename": filename, "llm_file": str(file1), "gold_file": str(file2),
                               "seed": seed, "error_summary": str(e),
                               "detailed_errors": error_details}, log, indent=2)
            except (OSError, TypeError, ValueError) as log_error:
                return False, filename, code, f"{e} (could not save diagnostics: {log_error})"

        return False, filename, code, str(e)

def test_close_parallel(llm_folder, gold_folder, gpus, delete=True, result_jsonl=None, analyze_quality=False):
    files = [f for f in os.listdir(llm_folder) if f.endswith(".py")]
    file_map = build_file_map()
    precision_thresholds_map = load_precision_thresholds()
    # Track correct executions
    correct_count = 0
    total_count = len(files)
    results = []

    gpu_pool = queue.Queue()
    for g in gpus:
        gpu_pool.put(g)

    failure_dir = Path(result_jsonl).resolve().parent / "test_failures" if result_jsonl else None

    def _dispatch(f1, f2):
        g = gpu_pool.get()
        try:
            return run_with_gpu(f1, f2, g, precision_thresholds_map, failure_dir=failure_dir)
        finally:
            gpu_pool.put(g)

    with ThreadPoolExecutor(max_workers=max(1, len(gpus))) as executor:
        futures = []

        for f in files:
            # Convert to absolute paths to avoid issues when subprocesses chdir.
            file1 = os.path.abspath(os.path.join(llm_folder, f))
            file2 = os.path.abspath(os.path.join(gold_folder, file_map.get(f, f)))
            futures.append(executor.submit(_dispatch, file1, file2))

        # Process the results
        for future in futures:
            is_correct, file_name, code, error_msg = future.result()
            result = {"file": file_name, "ok": is_correct, "code": code, "stderr": error_msg}
            
            if is_correct and analyze_quality and QUALITY_AVAILABLE:
                file_path = os.path.join(llm_folder, file_name)
                result["quality"] = analyze_code_quality(file_path)
            
            results.append(result)

            if is_correct:
                correct_count += 1
            elif delete:
                file_path = os.path.join(llm_folder, file_name)
                os.remove(file_path)
                print(f"Deleted {file_name}", flush=True)

    # Calculate and print the correct execution rate
    if total_count > 0:
        correct_rate = (correct_count / total_count) * 100
    else:
        correct_rate = 0

    assert total_count == len(files), "error in files"
    print(f"\nCorrect execution rate: {correct_rate:.2f}% = {correct_count} / {total_count}", flush=True)
    
    if result_jsonl:
        os.makedirs(os.path.dirname(result_jsonl) or ".", exist_ok=True)
        with open(result_jsonl, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    return results

_device_locks = {}


def run_with_gpu(file1, file2, gpu_id, precision_thresholds_map=None, *, failure_dir=None):
    # Set visibility before importing torch. Never reuse a candidate's CUDA context.
    assigned_gpu = _resolve_visible_gpu(gpu_id)
    timeout_s = int(os.getenv("KERNELBENCHX_EXE_TIMEOUT", "180"))
    with _device_locks.setdefault(assigned_gpu, threading.Lock()), tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "comparison.json"
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", file1, file2, str(output)]
        if failure_dir is not None:
            cmd.append(str(Path(failure_dir).resolve()))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=assigned_gpu, TRITON_F32_DEFAULT="ieee")
        proc = None
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=_REPO_DIR,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            _, stderr_text = proc.communicate(timeout=timeout_s)
            if proc.returncode or not output.exists():
                raise RuntimeError(f"worker exit {proc.returncode}: {(stderr_text or '')[-1000:]}")
            return json.loads(output.read_text())
        except subprocess.TimeoutExpired as exc:
            if proc is not None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.communicate()
            return False, os.path.basename(file1), "", f"TIMEOUT: killed worker after {timeout_s}s ({exc})"
        except (OSError, ValueError, RuntimeError) as exc:
            return False, os.path.basename(file1), "", str(exc)


def execute_4folders(root_folder, gpus, result_jsonl=None, analyze_quality=False):
    for folder in os.listdir(root_folder):
        llm_folder = os.path.join(root_folder, folder)
        if not os.path.isdir(llm_folder):
            continue
        rj = result_jsonl.replace(".jsonl", f"_{folder}.jsonl") if result_jsonl else None
        test_close_parallel(llm_folder, gold_folder, gpus, result_jsonl=rj, analyze_quality=analyze_quality)
        print(f"above is the compare execution for {folder}", flush=True)
        print("========"*30, flush=True)

def execute_4folder(folder, gpus, result_jsonl=None, analyze_quality=False):
    assert os.path.isdir(folder), ""
    test_close_parallel(folder, gold_folder, gpus, result_jsonl=result_jsonl, analyze_quality=analyze_quality)
    print(f"above is the compare execution for {folder}", flush=True)
    print("========"*30, flush=True)


def main():
    parser = argparse.ArgumentParser(description="Call Triton-G operator.")
    parser.add_argument('--folder', type=str, required=True, help="root folder contains multiple test folders or just ont folder.")
    parser.add_argument('--GPUs', type=str, required=True, help="number of GPU available.")
    parser.add_argument('--result_jsonl', type=str, default=None, help="Path to output structured results.")
    parser.add_argument('--analyze_quality', action='store_true', help="Enable code quality analysis (requires radon).")
    
    args = parser.parse_args()
    assert os.path.isdir(args.folder), ""
    gpus = _parse_gpus_arg(args.GPUs)
    py_files = [f for f in os.listdir(args.folder) if f.endswith('.py')]
    if len(py_files) == 0:
        execute_4folders(args.folder, gpus, args.result_jsonl, args.analyze_quality)
    else:
        execute_4folder(args.folder, gpus, args.result_jsonl, args.analyze_quality)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        outcome = compare_python_files(sys.argv[2], sys.argv[3], load_precision_thresholds(),
                                       failure_dir=sys.argv[5] if len(sys.argv) > 5 else None)
        Path(sys.argv[4]).write_text(json.dumps(outcome))
    else:
        main()
