"""Shared timing and input contract. No CUDA imports during offline analysis."""
import hashlib
import math
import os
import re
from pathlib import Path

SCHEMA_VERSION = 4
WARMUP_MS = 100
REP_MS = 1000
TRITON_F32_DEFAULT = "ieee"
KNOWN_GPUS = ("4090", "5090", "a100", "h20", "h800", "l20")


def require_protocol(env):
    if (env.get("schema") != SCHEMA_VERSION
            or env.get("warmup_ms") != WARMUP_MS
            or env.get("rep_ms") != REP_MS
            or env.get("statistic") != "median"
            or env.get("seed") != 0
            or env.get("tf32_matmul") is not False
            or env.get("tf32_cudnn") is not False
            or env.get("triton_f32_default") != TRITON_F32_DEFAULT
            or not env.get("torch")
            or not env.get("triton")
            or not env.get("cuda_build")
            or not env.get("compute_capability")
            or not isinstance(env.get("sm_count"), int) or env.get("sm_count") <= 0
            or not isinstance(env.get("total_memory_mib"), int) or env.get("total_memory_mib") <= 0
            or machine(env.get("gpu", "")) != env.get("machine")):
        raise ValueError("Unexpected benchmark protocol")


def machine(name):
    tokens = re.findall(r"[a-z]+[0-9]+|[0-9]+", str(name).lower())
    for key in KNOWN_GPUS:
        if key in tokens or "rtx" + key in tokens:
            return key
    raise ValueError(f"Unsupported GPU: {name}. Register a device before benchmarking.")


def configure_math():
    import torch
    os.environ["TRITON_F32_DEFAULT"] = TRITON_F32_DEFAULT
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def environment():
    import torch
    import triton

    configure_math()
    count = torch.cuda.device_count()
    if count < 1:
        raise ValueError("No CUDA devices available for benchmarking")
    sigs = {
        (
            torch.cuda.get_device_name(i),
            int(torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)),
            int(torch.cuda.get_device_properties(i).multi_processor_count),
        )
        for i in range(count)
    }
    if len(sigs) != 1:
        raise ValueError("Select a homogeneous GPU set with CUDA_VISIBLE_DEVICES")
    props = torch.cuda.get_device_properties(0)
    gpu = torch.cuda.get_device_name(0)
    return dict(
        seed=0,
        tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        tf32_cudnn=torch.backends.cudnn.allow_tf32,
        triton_f32_default=os.environ.get("TRITON_F32_DEFAULT"),
        schema=SCHEMA_VERSION,
        machine=machine(gpu),
        gpu=gpu,
        compute_capability=f"{props.major}.{props.minor}",
        sm_count=int(props.multi_processor_count),
        total_memory_mib=int(props.total_memory // (1024 * 1024)),
        torch=str(torch.__version__),
        cuda_build=torch.version.cuda,
        triton=triton.__version__,
        warmup_ms=WARMUP_MS,
        rep_ms=REP_MS,
        statistic="median",
    )


def template_hash(task):
    path = Path(__file__).parent / "golden_metrics" / (task + "_perf.py")
    digest = hashlib.sha256(path.read_bytes())
    # Invalidate measurements after changes to reference code or the timing runner.
    for source in [path.parent.parent / "performance_utils.py", Path(__file__)]:
        digest.update(source.read_bytes())
    refs = list((path.parents[2] / "data/kernelbenchx").glob("*/" + task + ".py"))
    if len(refs) != 1:
        raise ValueError(f"Expected one reference implementation for {task}")
    digest.update(refs[0].read_bytes())
    return digest.hexdigest()


def signature(value, tensor_type):
    if isinstance(value, tensor_type):
        return dict(shape=list(value.shape), dtype=str(value.dtype), stride=list(value.stride()))
    if isinstance(value, (tuple, list)):
        return {type(value).__name__: [signature(x, tensor_type) for x in value]}
    if isinstance(value, dict):
        return {"mapping": [[signature(k, tensor_type), signature(v, tensor_type)]
                            for k, v in value.items()]}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {type(value).__name__: value}
    raise TypeError(f"Unsupported input type: {type(value)}")


def validate(rows, task, env):
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty benchmark")
    digest = template_hash(task)
    for i, row in enumerate(rows):
        if row.get("environment") != env or row.get("template") != digest:
            raise ValueError(f"{task}: legacy or mismatched device, protocol or template")
        if row.get("index") != i or row.get("expected") != len(rows):
            raise ValueError(f"{task}: incomplete or reordered inputs")
        if row.get("ok") is not True or not row.get("signature"):
            raise ValueError(f"{task}: input {i} failed: {row.get('error', 'missing signature')}")
        for key in ("ms", "GB/s", "TFLOPS"):
            x = row.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0 or (key == "ms" and not x):
                raise ValueError(f"{task}: invalid {key} at input {i}")


def validate_pair(gen, ref, task, env):
    for rows in (gen, ref):
        validate(rows, task, env)
    if len(gen) != len(ref):
        raise ValueError(f"{task}: different input counts")
    for i, (a, b) in enumerate(zip(gen, ref)):
        if a["signature"] != b["signature"] or a["input_size"] != b["input_size"]:
            raise ValueError(f"{task}: input mismatch at {i}")
