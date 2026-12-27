"""Keep verified measurements separate from the archived unverified baselines."""
import json
import os
from pathlib import Path
import sys

METRICS = Path(__file__).resolve().parents[1] / "metrics"
sys.path.insert(0, str(METRICS))
import benchmark_config as config


def resolve_golden_results_dir(env=None):
    env = config.environment() if env is None else env
    actual = env["machine"]
    requested = os.environ.get("KERNELBENCHX_GOLDEN_MACHINE", "").strip().lower()
    if requested and requested != actual:
        raise ValueError(f"Requested {requested}, detected {actual}")
    override = os.environ.get("KERNELBENCHX_GOLDEN_RESULTS_DIR", "").strip()
    folder = Path(override).expanduser().resolve() if override else METRICS / "verified" / actual
    if (METRICS / "golden_results").resolve() in [folder, *folder.parents]:
        raise ValueError("Archived golden data cannot be used. Generate fresh baselines.")
    return str(folder)


def check_metadata(folder, env, *, create=False):
    folder = Path(folder)
    path = folder / "metadata.json"
    if create:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise ValueError("Use a new empty baseline directory or resume with --missing-only")
        with path.open("x", encoding="utf8") as f:
            json.dump(env, f, indent=2)
    if not path.exists() or json.loads(path.read_text()) != env:
        raise ValueError(f"Missing or incompatible {path}. Generate new golden timings.")


# Independent of the row count declared in the measurement itself.
INPUT_COUNTS = json.loads((METRICS / "input_counts.json").read_text())


def require_count(task, rows):
    if task not in INPUT_COUNTS or not isinstance(rows, list) or len(rows) != INPUT_COUNTS[task]:
        raise ValueError(f"{task}: input count does not match the published grid")


if __name__ == "__main__":
    # Keep CPU-only rejection/format checks usable without the GPU stack.
    try:
        import torch
    except ImportError:
        sys.exit(0)
    if torch.cuda.is_available():
        try:
            device = config.environment()
            check_metadata(resolve_golden_results_dir(device), device)
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            sys.exit(f"Golden preflight failed: {exc}")


def published_batches(folder, env):
    """Read the shipped manifest only for the offline reference collection."""
    import csv
    folder = Path(folder).resolve()
    if folder.parent != (METRICS / "reference_golden").resolve():
        return None
    if folder.name != env["machine"]:
        raise ValueError(f"Wrong device under {folder}")
    records = {}
    memory = {"original": env["total_memory_mib"]}
    with (folder.parent / "measurement_batches.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["gpu"] != folder.name:
                continue
            name, batch = row["task"], row["batch"]
            size = int(row["total_memory_mib"])
            if (name in records or batch not in {"original", "rerun"}
                    or size != memory.setdefault(batch, size)
                    or int(row["inputs"]) != INPUT_COUNTS.get(name)):
                raise ValueError(f"Invalid batch entry for {folder.name}/{name}")
            records[name] = (size, row["sha256"])
    if set(records) != set(INPUT_COUNTS):
        raise ValueError(f"Incomplete measurement manifest for {folder.name}")
    return records


def read_reference(path, env, batches):
    """Verify the exact bytes used for offline analysis before parsing them."""
    import hashlib
    path = Path(path)
    data = path.read_bytes()
    if batches is not None:
        size, digest = batches[path.stem]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Reference checksum mismatch: {path.name}")
        env = dict(env, total_memory_mib=size)
        config.require_protocol(env)
    return json.loads(data), env
