"""Detect repeated timing vectors across GPU directories, ignoring metadata."""
import argparse
import itertools
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metrics"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EVAL"))
from golden_path import config, require_count, published_batches, read_reference
import json


def audit(root, *, strict=False, selected=None):
    if not root.is_dir():
        raise ValueError(f"Golden directory not found: {root}. Generate baselines first.")
    tasks = json.loads((Path(__file__).resolve().parents[1] / "data/kernelbenchx_v1.json").read_text())
    names = {Path(t["file"]).stem for t in tasks}
    if selected is not None:
        unknown = set(selected) - names
        if unknown or not selected:
            raise ValueError(f"Invalid task selection: {sorted(unknown)}")
        names = set(selected)
    runs = {}
    checks = {}
    for gpu in ([root] if (root / "metadata.json").is_file() else sorted(root.iterdir())):
        if not gpu.is_dir():
            continue
        if strict and gpu.name in config.KNOWN_GPUS and not (gpu / "metadata.json").is_file():
            raise ValueError(f"Missing metadata under {gpu}")
        if not any(gpu.glob("*.json")):
            continue
        runs[gpu.name] = {}
        if strict:
            env = json.loads((gpu / "metadata.json").read_text())
            config.require_protocol(env)
            if gpu.name in ("5090","4090","a100","l20","h800","h20") and env["machine"] != gpu.name:
                raise ValueError(f"Wrong device under {gpu}")
            batches = published_batches(gpu, env)
            checks[gpu.name] = {"missing": [], "invalid": {}}

        for path in gpu.glob("*.json"):
            if path.stem not in names:
                continue
            try:
                if strict:
                    rows, task_env = read_reference(path, env, batches)
                    require_count(path.stem, rows)
                    config.validate(rows, path.stem, task_env)
                else:
                    rows = json.loads(path.read_text())
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                if not strict:
                    raise
                checks[gpu.name]["invalid"][path.stem] = str(exc)
                continue
            if rows and all(row.get("ms", 0) > 0 for row in rows):
                runs[gpu.name][path.stem] = [row["ms"] for row in rows]
        if strict:
            checks[gpu.name]["missing"] = sorted(names - runs[gpu.name].keys())
    if not runs:
        raise ValueError("No GPU directories")
    result = checks
    for a, b in itertools.combinations(runs, 2):
        common = runs[a].keys() & runs[b].keys()
        same = sorted(k for k in common if runs[a][k] == runs[b][k])
        partial = {}
        for k in common - set(same):
            x, y = runs[a][k], runs[b][k]
            count = sum(i == j for i, j in zip(x, y))
            large_same = sum(i == j and i >= 0.5 for i, j in zip(x, y))
            if (count >= 3 and count >= 0.8 * min(len(x), len(y))) or large_same >= 4:
                partial[k] = [count, len(x), len(y)]
        result[f"{a}/{b}"] = dict(common=len(common), missing=len(names)-len(common),
                                   identical=len(same), tasks=same, partial=partial)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--archive", action="store_true", help="Legacy vector comparison only")
    parser.add_argument("--tasks", nargs="+", help="Audit only these task names")
    args = parser.parse_args()
    try:
        report = audit(args.root, strict=not args.archive, selected=args.tasks)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    raise SystemExit(int(any(r["missing"] or r.get("identical") or r.get("partial") or r.get("invalid") for r in report.values())))
