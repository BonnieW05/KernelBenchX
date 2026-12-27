"""Compare passing tasks on a common set; always report full-suite coverage."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EVAL"))
from golden_path import config, require_count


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


def compare(paths, *, same_predictions=False):
    if not paths or len(set(map(str, paths))) != len(paths):
        raise ValueError("Provide distinct metrics files")
    software = set()
    predictions = None
    tasks = json.loads((Path(__file__).resolve().parents[1] / "data/kernelbenchx_v1.json").read_text())
    names = {item["file"] for item in tasks}
    records = {}
    for path in paths:
        data = json.loads(path.read_text())
        records[str(path)] = {}
        run_env = None
        for name, record in data.items():
            if record.get("perf_ok") is not True:
                continue
            if name not in names or not all(record.get(k) is True for k in (
                    "call_ok", "exe_ok", "baseline_matched", "input_complete")):
                raise ValueError(f"{path}: invalid performance claim for {name}")
            task = Path(name).stem
            rows = record.get("performance")
            require_count(task, rows)
            if not all(isinstance(row, dict) for row in rows):
                raise ValueError(f"{path}: malformed timing rows for {name}")
            env = rows[0].get("environment")
            if not isinstance(env, dict):
                raise ValueError(f"{path}: missing environment for {name}")
            config.require_protocol(env)
            config.validate(rows, task, env)
            if run_env is not None and env != run_env:
                raise ValueError(f"{path}: mixed GPU or environment at {name}")
            run_env = env
            records[str(path)][name] = record
            total = math.fsum(row["ms"] for row in rows)
            if (not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in
                        (record.get("runtime_ms"), record.get("reference_ms"), record.get("speedup")))
                    or not math.isclose(record["runtime_ms"], total)
                    or not math.isclose(record["reference_ms"] / total, record["speedup"])):
                raise ValueError(f"Inconsistent speedup: {name}")
        if run_env is not None:
            software.add(tuple(run_env[k] for k in (
                "schema", "torch", "cuda_build", "triton", "seed", "statistic",
                "warmup_ms", "rep_ms", "tf32_matmul", "tf32_cudnn", "triton_f32_default")))
        if same_predictions:
            current = {name: r.get("code") for name, r in data.items() if name in names}
            if any(not isinstance(c, str) for c in current.values()):
                raise ValueError("Missing candidate source")
            if predictions is not None and predictions != current:
                raise ValueError("Different predictions or task sets")
            predictions = current
    if len(software) > 1:
        raise ValueError("Cannot pool different software or measurement protocols")
    common = set.intersection(*(set(d) for d in records.values()))
    for name in sorted(common):
        signatures = [json.dumps([(x["template"], x["signature"]) for x in d[name]["performance"]],
                                 sort_keys=True) for d in records.values()]
        if len(set(signatures)) != 1:
            raise ValueError(f"Cannot pool different inputs or revisions: {name}")
    report = {}
    for path, d in records.items():
        common_sps = sorted(float(d[n]["speedup"]) for n in common)
        report[path] = dict(
            valid=len(d),
            fast_1=sum(x["speedup"] > 1 for x in d.values()) / len(names),
            fast_p={
                f"{thr:.1f}": sum(x["speedup"] > thr for x in d.values()) / len(names)
                for thr in (0.5, 0.8, 1.0, 1.2, 1.5, 2.0)
            },
            common_geomean=(math.exp(math.fsum(math.log(s) for s in common_sps) / len(common_sps))
                            if common_sps else None),
            common_median=_quantile(common_sps, 0.5),
            common_p25=_quantile(common_sps, 0.25),
            common_p75=_quantile(common_sps, 0.75),
        )
    return dict(manifest_total=len(names), common_count=len(common), common_tasks=sorted(common), runs=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", nargs="+", type=Path)
    parser.add_argument("--same-predictions", action="store_true",
                        help="Require identical code and submission coverage across devices")
    args = parser.parse_args()
    print(json.dumps(compare(args.metrics, same_predictions=args.same_predictions), indent=2))
