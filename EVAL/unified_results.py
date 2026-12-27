#!/usr/bin/env python3
import json
import os
import argparse

import math

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
_METADATA_PATH = os.path.join(_EVAL_DIR, "../data/kernelbenchx_v1.json")


def _quantile(sorted_vals, q: float):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _build_basename_to_fullpath():
    """Build a mapping from bare filename (e.g. 'sqrt.py') to full relative path
    (e.g. 'Math/sqrt.py') using the benchmark metadata."""
    mapping = {}
    if not os.path.exists(_METADATA_PATH):
        return mapping
    try:
        with open(_METADATA_PATH, "r", encoding="utf-8") as f:
            items = json.load(f)
        for item in items:
            full = item.get("file", "")
            if full:
                mapping[os.path.basename(full)] = full
    except Exception:
        pass
    return mapping


def _read_perf_log_error(perf_results_dir, op_name):
    """Read error message from perf_logs/*.err files if available."""
    if not perf_results_dir:
        return ""
    # perf_logs is sibling to perf_results
    logs_dir = os.path.join(os.path.dirname(perf_results_dir), "perf_logs")
    if not os.path.isdir(logs_dir):
        return ""
    # Try both <op>_perf.py.err and <op>.py.err
    candidates = [
        os.path.join(logs_dir, f"{op_name}_perf.py.err"),
        os.path.join(logs_dir, f"{op_name}.py.err"),
    ]
    for err_path in candidates:
        if os.path.exists(err_path):
            try:
                content = open(err_path, 'r', encoding='utf-8', errors='replace').read().strip()
                if content:
                    # Truncate to avoid huge error messages
                    return content[-1000:]
            except Exception:
                pass
    return ""


def merge_results(call_jsonl, exe_jsonl, eff_jsonl, perf_results_dir, output_json):
    """Merge Call/Exe/Perf results into a unified JSON with table-friendly fields."""

    # basename -> fullpath, e.g. 'sqrt.py' -> 'Math/sqrt.py'
    base_to_full = _build_basename_to_fullpath()

    def _normalize_key(file_key):
        """Normalize a bare filename to its full relative path if possible."""
        if os.sep not in file_key and "/" not in file_key:
            return base_to_full.get(file_key, file_key)
        return file_key

    def load_jsonl(path, normalize=False):
        if not os.path.exists(path):
            return {}
        result = {}
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                key = _normalize_key(item["file"]) if normalize else item["file"]
                if key in result:
                    raise ValueError(f"Duplicate task {key} in {path}")
                result[key] = item
        return result

    def load_perf_data(perf_dir):
        perf_data = {}
        if not os.path.exists(perf_dir):
            return perf_data
        for fname in os.listdir(perf_dir):
            if fname.endswith('.json'):
                fpath = os.path.join(perf_dir, fname)
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                py_name = fname.replace('.json', '.py')
                # Normalize to full path
                key = _normalize_key(py_name)
                perf_data[key] = data
        return perf_data

    def _is_number(v):
        return isinstance(v, (int, float))

    def _na_if_needed(value, use_na):
        if use_na:
            return "N/A"
        return value

    # call_acc writes full paths; exe/eff write bare filenames — normalize the latter
    call_results = load_jsonl(call_jsonl, normalize=True) if call_jsonl else {}
    exe_results = load_jsonl(exe_jsonl, normalize=True) if exe_jsonl else {}
    eff_results = load_jsonl(eff_jsonl, normalize=True) if eff_jsonl else {}
    perf_data = load_perf_data(perf_results_dir) if perf_results_dir else {}

    all_files = set(call_results.keys()) | set(exe_results.keys()) | set(eff_results.keys())

    unified = {}
    for fname in sorted(all_files):
        call_data = call_results.get(fname, {})
        exe_data = exe_results.get(fname, {})
        eff_data = eff_results.get(fname, {})
        perf = perf_data.get(fname, [])

        compile_ok = call_data.get("ok") is True
        correctness_ok = compile_ok and exe_data.get("ok") is True
        # Perf is meaningful only when execution is correct.
        expected = eff_data.get("expected_inputs", 0)
        succeeded = sum(row.get("ok") is True for row in perf)
        complete = (eff_data.get("input_complete") is True and
                    expected == len(perf) == succeeded and succeeded > 0)
        matched = eff_data.get("baseline_matched") is True
        valid_numbers = all(type(x) in (float, int) and math.isfinite(x) and x > 0
                            for x in (eff_data.get("speedup"), eff_data.get("runtime_ms"),
                                      eff_data.get("reference_ms")))
        if complete and valid_numbers:
            measured = [r.get("ms") for r in perf]
            valid_numbers = (
                all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in measured)
                and math.isclose(math.fsum(measured), eff_data["runtime_ms"])
                and math.isclose(eff_data["reference_ms"] / eff_data["runtime_ms"], eff_data["speedup"])
                and all(r.get("expected") == expected and r.get("index") == i
                        for i, r in enumerate(perf))
            )
        perf_ok = (correctness_ok and eff_data.get("ok") is True and complete and matched
                   and valid_numbers and not eff_data.get("is_suspect"))
        should_na = (not perf_ok) or (not correctness_ok)

        code_quality = call_data.get("code_quality", {})
        maintainability = code_quality.get("maintainability_index", "N/A")
        if not _is_number(maintainability):
            maintainability = "N/A"

        runtime_ms = eff_data.get("runtime_ms", "N/A")
        gbs = eff_data.get("gbs", "N/A")
        tflops = eff_data.get("tflops", "N/A")
        speedup = eff_data.get("speedup", "N/A")
        shape_geomean_speedup = eff_data.get("shape_geomean_speedup", "N/A")
        dtype = eff_data.get("dtype", "")

        # Prefer perf-stage errors: call/exe stderr often contains noisy warnings (e.g., PyTorch warnings
        # when numpy is missing). Prioritizing those can hide the real perf failure cause (e.g., empty perf json,
        # aggregation errors).
        error_msg = eff_data.get("error", "") or ""
        if not error_msg:
            error_msg = call_data.get("stderr", "") or exe_data.get("stderr", "")
        if not error_msg and correctness_ok and not perf_ok and perf_results_dir:
            op = os.path.splitext(os.path.basename(fname))[0]
            expected_perf_json = os.path.join(perf_results_dir, f"{op}.json")
            # First try to read actual error from perf_logs
            log_err = _read_perf_log_error(perf_results_dir, op)
            if log_err:
                error_msg = f"perf error: {log_err}"
            else:
                try:
                    if not os.path.exists(expected_perf_json):
                        error_msg = "missing perf json (no log error found)"
                    elif os.path.getsize(expected_perf_json) <= 2:
                        error_msg = "empty perf json"
                except Exception:
                    pass

        unified[fname] = {
            "file": fname,
            # --- primary status flags (single canonical set) ---
            "call_ok": compile_ok,
            "exe_ok": correctness_ok,
            "perf_ok": perf_ok,
            "input_complete": complete,
            "baseline_matched": matched,
            "expected_inputs": perf[0].get("expected") if perf else None,
            "successful_inputs": succeeded,
            "failed_inputs": (max(len(perf), perf[0].get("expected", 0)) - succeeded) if perf else None,
            "validity_flags": eff_data.get("validity_flags", []),
            "reference_ms": eff_data.get("reference_ms") if perf_ok else None,
            # --- performance numbers (shown when perf ran; N/A otherwise) ---
            "dtype": dtype,
            "runtime_ms": _na_if_needed(runtime_ms, should_na),
            "gbs": _na_if_needed(gbs, should_na),
            "tflops": _na_if_needed(tflops, should_na),
            "speedup": _na_if_needed(speedup, should_na),
            "shape_geomean_speedup": _na_if_needed(shape_geomean_speedup, should_na),
            # --- code quality ---
            "maintainability": maintainability,
            "code_quality": code_quality,
            # --- per-size perf data & error detail (preserved even on partial failure for diagnostics) ---
            "performance": perf,
            "error": error_msg or ("missing or invalid performance" if correctness_ok and not perf_ok else ""),
            "code": call_data.get("code", ""),
        }

    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(unified, f, indent=2)

    # Count pass/fail by stage
    total = len(unified)
    call_passed = sum(1 for v in unified.values() if v["call_ok"])
    exe_passed = sum(1 for v in unified.values() if v["call_ok"] and v["exe_ok"])
    perf_passed = sum(1 for v in unified.values() if v["call_ok"] and v["exe_ok"] and v["perf_ok"])
    
    # Global average speedup: sum(golden reference total ms) / sum(generated total ms)
    # Reference times must come from golden_results/*.json. If you mistakenly use perf_results for both
    # numerator and denominator (same source as runtime_ms), the ratio will be ~1.0 by construction.
    total_ref_ms_sum = 0.0
    total_gen_ms_sum = 0.0

    for fname, data in unified.items():
        if not data["perf_ok"] or not isinstance(data.get("runtime_ms"), (int, float)):
            continue
        ref_ms = data["reference_ms"]
        if ref_ms <= 0:
            continue
        total_ref_ms_sum += ref_ms
        total_gen_ms_sum += float(data["runtime_ms"])

    # Note: sum(ref)/sum(gen) is sensitive to extreme generated runtimes (e.g., a single anomalous timing row).
    avg_speedup_global = (
        total_ref_ms_sum / total_gen_ms_sum if total_gen_ms_sum > 0 else 0.0
    )
    # Per-task arithmetic mean: matches per-op speedup in 2_efficiency and is less dominated by extreme totals.
    speedups = []
    for fname, data in unified.items():
        if not data["perf_ok"]:
            continue
        sp = data.get("speedup")
        if isinstance(sp, (int, float)) and sp > 0:
            speedups.append(float(sp))
    avg_speedup_per_task = sum(speedups) / len(speedups) if speedups else 0.0

    with open(_METADATA_PATH, encoding="utf-8") as stream:
        manifest = {item["file"] for item in json.load(stream)}
    official = [unified.get(name, {}) for name in manifest]
    accepted = sorted(float(r["speedup"]) for r in official if r.get("perf_ok"))
    manifest_len = len(manifest)
    manifest_counts = {
        key: sum(bool(r.get(key)) for r in official)
        for key in ("call_ok", "exe_ok", "perf_ok")
    }
    # Write summary.json
    summary = {
        "method": os.path.basename(os.path.dirname(output_json)),
        "total": total,
        "manifest_total": manifest_len,
        "manifest_missing": sorted(manifest - unified.keys()),
        "manifest_pass_counts": manifest_counts,
        "manifest_rates": {
            "call_rate": round(manifest_counts["call_ok"] / manifest_len * 100, 2) if manifest_len else 0.0,
            "exe_rate": round(manifest_counts["exe_ok"] / manifest_len * 100, 2) if manifest_len else 0.0,
            "perf_rate": round(manifest_counts["perf_ok"] / manifest_len * 100, 2) if manifest_len else 0.0,
        },
        "fast_1": (sum(x > 1.0 for x in accepted) / manifest_len) if manifest_len else 0.0,
        "fast_p": {
            f"{thr:.1f}": (sum(x > thr for x in accepted) / manifest_len if manifest_len else 0.0)
            for thr in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)
        },
        "geomean_speedup_valid": (math.exp(math.fsum(map(math.log, accepted)) / len(accepted))
                                  if accepted else None),
        "median_speedup_valid": _quantile(accepted, 0.5),
        "p25_speedup_valid": _quantile(accepted, 0.25),
        "p75_speedup_valid": _quantile(accepted, 0.75),
        "call_pass": call_passed,
        "call_rate": round(call_passed / total * 100, 1) if total else 0.0,
        "exe_pass": exe_passed,
        "exe_rate": round(exe_passed / total * 100, 1) if total else 0.0,
        "perf_pass": perf_passed,
        "perf_rate": round(perf_passed / total * 100, 1) if total else 0.0,
        "avg_speedup": round(avg_speedup_global, 3),
        "avg_speedup_global": round(avg_speedup_global, 3),
        "avg_speedup_per_task": round(avg_speedup_per_task, 3),
    }
    
    summary_json = os.path.join(os.path.dirname(output_json), "summary.json")
    if os.path.abspath(summary_json) == os.path.abspath(output_json):
        summary_json = output_json + ".summary.json"
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print("Unified Results Summary:")
    print(f"{'='*60}")
    print(f"Total: {total}")
    print(f"Call Accuracy:  {call_passed}/{total} ({summary['call_rate']:.1f}%)")
    print(f"Exe Accuracy:   {exe_passed}/{total} ({summary['exe_rate']:.1f}%)")
    print(f"Perf Passed:    {perf_passed}/{total} ({summary['perf_rate']:.1f}%)")
    print(
        f"Avg Speedup (global sum_ref/sum_gen): {avg_speedup_global:.3f}x  "
        f"|  (per-task mean): {avg_speedup_per_task:.3f}x"
    )
    print(f"Output: {output_json}")
    print(f"Summary: {summary_json}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--call', type=str, default=None)
    parser.add_argument('--exe', type=str, default=None)
    parser.add_argument('--eff', type=str, default=None)
    parser.add_argument('--perf_dir', type=str, default=None)
    parser.add_argument('--output', type=str, required=True)
    args = parser.parse_args()
    
    merge_results(args.call, args.exe, args.eff, args.perf_dir, args.output)
