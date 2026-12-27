import os
import re
import json
import math
import argparse
from triton_validator import check_triton_validity

try:
    import torch
except Exception:
    torch = None

from golden_path import resolve_golden_results_dir, config, check_metadata, require_count, published_batches, read_reference
from pathlib import Path

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
_PERF_DIR = os.path.normpath(os.path.join(_EVAL_DIR, "../metrics"))

_GOLDEN_METRICS_DIR = os.path.join(_PERF_DIR, "golden_metrics")
_DEFAULT_DTYPE = "float32"


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _infer_dtype_from_name(op_name: str):
    name = op_name.lower()
    for token in ("fp16", "bf16", "fp32", "fp64", "int8", "int4", "w8a8", "w4a16"):
        if token in name:
            return token
    return ""


def _extract_dtype(file_json: str):
    op_name = file_json.replace(".json", "")
    perf_py = os.path.join(_GOLDEN_METRICS_DIR, f"{op_name}_perf.py")
    name_guess = _infer_dtype_from_name(op_name)
    if not os.path.exists(perf_py):
        return name_guess or _DEFAULT_DTYPE
    text = Path(perf_py).read_text()
    m = re.search(r"def __init__\s*\(\s*self\s*,\s*dtype\s*=\s*([^,\)\n]+)", text)
    if not m:
        return name_guess or _DEFAULT_DTYPE
    raw = m.group(1).strip()
    if raw.startswith("torch."):
        return raw.split(".", 1)[1]
    if raw in ("None", "NoneType", "null"):
        return name_guess or _DEFAULT_DTYPE
    return raw or name_guess or _DEFAULT_DTYPE


def _collect_signature_dtypes(sig):
    dtypes = []
    if isinstance(sig, dict):
        if "dtype" in sig and "shape" in sig and isinstance(sig["dtype"], str):
            dt = sig["dtype"]
            if dt.startswith("torch."):
                dt = dt.split(".", 1)[1]
            dtypes.append(dt)
        else:
            for v in sig.values():
                dtypes.extend(_collect_signature_dtypes(v))
    elif isinstance(sig, list):
        for item in sig:
            dtypes.extend(_collect_signature_dtypes(item))
    return dtypes


def _extract_dtype_from_rows(rows, file_json: str):
    op_name = file_json.replace(".json", "")
    name_guess = _infer_dtype_from_name(op_name)
    if name_guess in ("w8a8", "w4a16", "int8", "int4"):
        return name_guess
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and row.get("signature"):
                dtypes = _collect_signature_dtypes(row["signature"])
                if dtypes:
                    for dt in dtypes:
                        if any(dt.startswith(p) for p in ("float", "bfloat", "complex")):
                            return dt
                    return dtypes[0]
    return _extract_dtype(file_json)


def _aggregate_perf(data_gen, file_name):
    if not isinstance(data_gen, list) or len(data_gen) == 0:
        raise ValueError(
            f"{file_name}: empty generated perf JSON (no valid timing rows in perf_results; "
            f"often means all input sizes failed in run_benchmark). This is independent of the golden reference JSON."
        )

    total_runtime_ms = 0.0
    total_bytes_gb = 0.0
    total_flops_t = 0.0

    for idx, item in enumerate(data_gen):
        ms = _to_float(item.get("ms"))
        gbs = _to_float(item.get("GB/s"))
        tflops = _to_float(item.get("TFLOPS"))
        if ms is None or gbs is None or tflops is None:
            raise ValueError(f"{file_name}: invalid perf row index={idx}, require ms/GB/s/TFLOPS")
        if ms <= 0:
            raise ValueError(f"{file_name}: invalid ms={ms} at row index={idx}")

        total_runtime_ms += ms
        total_bytes_gb += gbs * (ms / 1000.0)
        total_flops_t += tflops * (ms / 1000.0)

    agg_gbs = total_bytes_gb / total_runtime_ms * 1000.0
    agg_tflops = total_flops_t / (total_runtime_ms / 1000.0)
    return {
        "runtime_ms": total_runtime_ms,
        "gbs": round(agg_gbs, 4),
        "tflops": round(agg_tflops, 4),
    }


def _calculate_speedup_and_metrics(path_gen, path_ref, file_name, env=None, batches=None):
    env = config.environment() if env is None else env
    gen = json.loads(Path(path_gen).read_text())
    ref, env = read_reference(path_ref, env, batches)
    require_count(Path(file_name).stem, ref)
    config.validate_pair(gen, ref, Path(file_name).stem, env)
    metrics = _aggregate_perf(gen, file_name)
    total = sum(row["ms"] for row in ref)
    shape_ratios = [r_row["ms"] / g_row["ms"] for r_row, g_row in zip(ref, gen)]
    shape_geomean = math.exp(math.fsum(math.log(r) for r in shape_ratios) / len(shape_ratios))
    actual_dtype = _extract_dtype_from_rows(gen, Path(path_gen).name)
    metrics.update(
        expected_inputs=len(ref),
        successful_inputs=len(gen),
        reference_ms=total,
        shape_geomean_speedup=shape_geomean,
        dtype=actual_dtype,
    )
    return total / metrics["runtime_ms"], metrics, total, metrics["runtime_ms"]


def statis(gen_folder, result_jsonl=None, offline_ref=None):
    if offline_ref:
        ref_dir = Path(offline_ref)
        env = json.loads((ref_dir / "metadata.json").read_text())
        config.require_protocol(env)
    else:
        env = config.environment()
        ref_dir = resolve_golden_results_dir(env)
    check_metadata(ref_dir, env)
    batches = published_batches(ref_dir, env) if offline_ref else None
    files = [f for f in os.listdir(gen_folder) if f.endswith(".json")]
    results = []
    speedups = []
    total_ref_ms_sum = 0.0
    total_gen_ms_sum = 0.0
    
    # Thresholds for filtering anomalous values.
    ABNORMAL_RUNTIME_THRESHOLD_MS = 10000  # >10s total runtime is considered abnormally slow
    ABNORMAL_SPEEDUP_THRESHOLD = 0.01      # speedup < 0.01x is considered abnormally slow

    print("\n" + "=" * 60)
    print("Performance Results:")
    print("=" * 60)

    for f in files:
        path_gen = os.path.join(gen_folder, f)
        path_ref = os.path.join(ref_dir, f)
        file_py = f.replace(".json", ".py")
        code_path = Path(gen_folder).resolve().parent / "perf_scripts" / file_py
        code = code_path.read_text() if os.path.exists(code_path) else ""
        try:
            probe_rows = json.loads(Path(path_gen).read_text()) if os.path.exists(path_gen) else None
        except Exception:
            probe_rows = None
        if not probe_rows and os.path.exists(path_ref):
            try:
                probe_rows = json.loads(Path(path_ref).read_text())
            except Exception:
                probe_rows = None
        dtype = _extract_dtype_from_rows(probe_rows, f)

        fail_row = {
            "file": file_py,
            "ok": False,
            "dtype": dtype,
            "runtime_ms": "N/A",
            "gbs": "N/A",
            "tflops": "N/A",
            "speedup": None,
            "error": "",
            "code": code,
        }

        if not os.path.exists(path_ref):
            print(f"  {file_py}: SKIP (no reference)")
            fail_row["error"] = "no reference"
            results.append(fail_row)
            continue

        try:
            speedup, metrics, total_ms_ref, total_ms_gen = _calculate_speedup_and_metrics(path_gen, path_ref, file_py, env, batches)
        except Exception as e:
            print(f"  {file_py}: FAIL ({e})")
            fail_row["error"] = str(e)
            results.append(fail_row)
            continue

        # Detect abnormal performance (very long runtime or extremely low speedup).
        is_abnormal = (metrics["runtime_ms"] > ABNORMAL_RUNTIME_THRESHOLD_MS or 
                      speedup < ABNORMAL_SPEEDUP_THRESHOLD)
        
        # Code validity check
        validity = {}
        if check_triton_validity and code:
            validity = check_triton_validity(code, speedup, task=Path(file_py).stem)
            if validity.get("is_suspect") or is_abnormal:
                flags = validity.get("flags", [])
                if is_abnormal:
                    flags.append(f"abnormal_perf(runtime={metrics['runtime_ms']:.1f}ms,speedup={speedup:.4f}x)")
                print(f"  {file_py}: {speedup:.4f}x ⚠️ {flags}")
            else:
                print(f"  {file_py}: {speedup:.4f}x")
        else:
            if is_abnormal:
                print(f"  {file_py}: {speedup:.4f}x ⚠️ ABNORMAL (runtime={metrics['runtime_ms']:.1f}ms)")
            else:
                print(f"  {file_py}: {speedup:.4f}x")
        
        # Keep slow measurements. Reject missing or structurally invalid sources.
        if not code or validity.get("is_suspect"):
            fail_row["validity_flags"] = validity.get("flags", [])
            fail_row["error"] = "missing source" if not code else "suspect implementation: " + ", ".join(validity["flags"])
            results.append(fail_row)
            continue
        if is_abnormal:
            validity.setdefault("flags", []).append("slow_measurement")
        speedups.append(speedup)
        total_ref_ms_sum += total_ms_ref
        total_gen_ms_sum += total_ms_gen
        results.append(
            {
                "file": file_py,
                "ok": True,
                "input_complete": True,
                "baseline_matched": True,
                "reference_ms": total_ms_ref,
                "expected_inputs": metrics["expected_inputs"],
                "successful_inputs": metrics["successful_inputs"],
                "dtype": metrics.get("dtype", dtype),
                "runtime_ms": metrics["runtime_ms"],
                "gbs": metrics["gbs"],
                "tflops": metrics["tflops"],
                "speedup": speedup,
                "shape_geomean_speedup": metrics["shape_geomean_speedup"],
                "error": "",
                "code": code,
                "validity_flags": validity.get("flags", []),
                "is_suspect": validity.get("is_suspect", False),
            }
        )

    abnormal_count = sum("slow_measurement" in r.get("validity_flags", []) for r in results)
    
    if speedups:
        # Include slow but valid measurements in the arithmetic mean.
        avg_speedup = sum(speedups) / len(speedups)
        # Also compute a global time-weighted speedup for reference.
        total_time_speedup = total_ref_ms_sum / total_gen_ms_sum if total_gen_ms_sum > 0 else 0
        print("\n" + "-" * 60)
        print(f"Average Speedup (accepted cases): {avg_speedup:.4f}x ({len(speedups)}/{len(files)} passed)")
        if abnormal_count > 0:
            print(f"Slow cases retained: {abnormal_count} (runtime>{ABNORMAL_RUNTIME_THRESHOLD_MS}ms or speedup<{ABNORMAL_SPEEDUP_THRESHOLD}x)")
        print(f"Total Time Speedup (accepted): {total_time_speedup:.4f}x")
    else:
        print("\nNo successful benchmarks")
    print("=" * 60 + "\n")

    if result_jsonl:
        os.makedirs(os.path.dirname(result_jsonl) or ".", exist_ok=True)
        with open(result_jsonl, "w", encoding="utf-8") as f_out:
            for r in results:
                f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    return results


def arg_parser():
    parser = argparse.ArgumentParser(description="Efficiency statistics")
    parser.add_argument("--gen_folder", type=str, required=True, help="The generated folder path")
    parser.add_argument("--result_jsonl", type=str, default=None, help="Path to output structured results.")
    parser.add_argument("--offline-ref", help="Verified run directory for CPU-only reanalysis")
    return parser.parse_args()


if __name__ == "__main__":
    args = arg_parser()
    statis(args.gen_folder, args.result_jsonl, args.offline_ref)