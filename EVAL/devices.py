"""Interpret CLI GPU ordinals relative to the parent's CUDA visibility mask."""
import os
import sys


def parse_gpus(value):
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    tokens = [s.strip() for s in value.split(",")]
    if not all(s.isdecimal() for s in tokens):
        raise ValueError("Expected GPU indices such as 0 or 0,1")
    indices = list(map(int, tokens))
    if len(set(map(resolve_gpu, indices))) != len(indices):
        raise ValueError("Duplicate GPU selection")
    return indices


def resolve_gpu(index):
    index = int(index)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if index < 0:
        raise ValueError("Negative GPU index")
    if mask is None:
        return str(index)
    visible = [s.strip() for s in mask.split(",")]
    if index >= len(visible) or any(not s or s == "-1" for s in visible):
        raise ValueError(f"GPU {index} unavailable under CUDA_VISIBLE_DEVICES={mask!r}")
    return visible[index]


if __name__ == "__main__":
    print(",".join(map(resolve_gpu, parse_gpus(sys.argv[1]))))
