import benchmark_config as config
import torch
import triton
import triton.language as tl

from typing import Callable
import json
import os
import re
import tempfile
import threading

_COMPILE_LOCK = threading.Lock()


def _atomic_json_dump(file_path: str, payload):
    dir_name = os.path.dirname(os.path.abspath(file_path)) or "."
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=dir_name)
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            json.dump(payload, f, indent=4)
        os.replace(tmp_path, file_path)
    finally:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except Exception:
            pass


class do_bench_config():
    def __init__(
            self,
            warm_up=config.WARMUP_MS,
            repetition=config.REP_MS,
            grad_to_none=None,
            quantiles=[0.5, 0.8, 0.2],
            return_mode="median"
    ):
        self.warm_up = warm_up
        self.repetition = repetition
        self.grad_to_none = grad_to_none
        self.quantiles = quantiles
        self.return_mode = return_mode

class Performance_Metrics:
    def __init__(
            self,
            op_name,
            dtype=None,
            is_backward=False,
            **kwargs
    ):
        import random
        random.seed(0)
        torch.manual_seed(0)
        config.configure_math()
        self.op_name = op_name
        self.dtype = dtype
        if is_backward:
            self.op_name += 'backward'
        self.kwargs = kwargs

        self.input_tensors = []
        self.do_bench_config = do_bench_config()

    def get_input_tensors(self):
        raise NotImplementedError("You must implement this method to get input tensors")

    def to_cuda(self, input_tensor):
        raise NotImplementedError("You must implement this method to get input tensors")
    
    def call_op(self, input_tensor):
        raise NotImplementedError("You must implement this method to call the op")

    def get_do_bench_config(self):
        self.do_bench_config = do_bench_config()

    def make_reset_fn(self, input_tensor):
        """Optional hook for in-place / stateful operators.

        Return a zero-arg callable that restores mutated tensors on the active CUDA stream
        outside timed intervals, or None for stateless operators.
        """
        return None

    @staticmethod
    def snapshot_tensors(tensors):
        """Create a stream-ordered D2D restore closure for a collection of mutable CUDA tensors."""
        pairs = [(t, t.detach().clone()) for t in tensors if isinstance(t, torch.Tensor)]

        def _reset():
            for dst, src in pairs:
                dst.data.copy_(src)

        return _reset

    def get_runtime(self, op: Callable):
        ms, min_ms, max_ms = triton.testing.do_bench(
            op,
            warmup=self.do_bench_config.warm_up,
            rep=self.do_bench_config.repetition,
            quantiles=self.do_bench_config.quantiles,
            return_mode=self.do_bench_config.return_mode
        )
        return ms

    def get_runtime_with_reset(self, op: Callable, reset_fn: Callable):
        """Benchmark stateful/in-place ops by resetting state and flushing L2 strictly outside CUDA Event intervals."""
        cuda_ok = (
            hasattr(torch, "cuda")
            and callable(getattr(torch.cuda, "is_available", None))
            and torch.cuda.is_available() is True
        )
        if not cuda_ok:
            return self.get_runtime(lambda: (reset_fn(), op())[1])

        warmup_ms = float(self.do_bench_config.warm_up)
        rep_ms = float(self.do_bench_config.repetition)
        l2_bytes = 256 * 1024 * 1024
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            l2_bytes = max(l2_bytes, int(getattr(props, "L2_cache_size", 0)) * 2)
        except Exception:
            pass
        l2_cache = torch.empty(l2_bytes, dtype=torch.int8, device="cuda")

        # Initial compile / warm run
        reset_fn()
        op()
        torch.cuda.synchronize()

        # Estimate full cycle duration (reset + L2 flush + op) so total repetition wall time stays bounded by rep_ms
        probe_n = 5
        cycle_start = torch.cuda.Event(enable_timing=True)
        cycle_end = torch.cuda.Event(enable_timing=True)
        cycle_start.record()
        for _ in range(probe_n):
            reset_fn()
            l2_cache.zero_()
            op()
        cycle_end.record()
        torch.cuda.synchronize()
        step_ms = max(float(cycle_start.elapsed_time(cycle_end)) / probe_n, 1e-3)

        n_warmup = max(5, int(warmup_ms / step_ms))
        n_rep = max(25, int(rep_ms / step_ms))

        for _ in range(n_warmup):
            reset_fn()
            l2_cache.zero_()
            op()
        torch.cuda.synchronize()

        start_events = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        end_events = [torch.cuda.Event(enable_timing=True) for _ in range(n_rep)]
        for i in range(n_rep):
            reset_fn()
            l2_cache.zero_()
            start_events[i].record()
            op()
            end_events[i].record()
        torch.cuda.synchronize()

        times = sorted(float(s.elapsed_time(e)) for s, e in zip(start_events, end_events))
        del l2_cache
        return times[len(times) // 2]
    
    def get_gbps(self, input_tensor, runtime):
        raise NotImplementedError("You must implement this method to get the method to calculate GBPS")

    def get_tflops(self, input_tensor, runtime):
        raise NotImplementedError("You must implement this method to get the method to calculate TFLOPS")

    def run_benchmark(self):
        import random
        results_path = os.environ.get("KERNELBENCHX_RESULTS_PATH", "/tmp/kernelbenchx_perf_results")

        def _input_size_of(inp):
            # Recursively serialize shapes for nested inputs, e.g.:
            # - (tensor,)
            # - ([t1, t2], divisor)
            # - nested lists/tuples
            # This avoids mixing non-JSON-serializable Tensors into the output.
            if isinstance(inp, torch.Tensor):
                return list(inp.shape)
            if isinstance(inp, (list, tuple)):
                return [_input_size_of(x) for x in inp]
            if isinstance(inp, dict):
                return {str(k): _input_size_of(v) for k, v in inp.items()}
            return inp

        results = []
        env = config.environment()
        digest = config.template_hash(self.op_name)
        cuda_ok = (
            hasattr(torch, "cuda")
            and callable(getattr(torch.cuda, "is_available", None))
            and torch.cuda.is_available() is True
        )
        for index, input_tensor_ in enumerate(self.input_tensors):
            random.seed(index)
            torch.manual_seed(index)
            if cuda_ok:
                torch.cuda.manual_seed_all(index)
            row = dict(index=index, expected=len(self.input_tensors), template=digest,
                       environment=env, ok=False)
            results.append(row)
            try:
                input_tensor = self.to_cuda(input_tensor_)
                row["signature"] = config.signature(input_tensor, torch.Tensor)
                reset_fn = self.make_reset_fn(input_tensor)
                op = lambda : self.call_op(input_tensor)
                ms = self.get_runtime_with_reset(op, reset_fn) if reset_fn is not None else self.get_runtime(op)
                gbps = self.get_gbps(input_tensor, ms)
                tflops = self.get_tflops(input_tensor, ms)
                result = {
                    "input_size": _input_size_of(input_tensor),
                    "ms": ms,
                    "GB/s": gbps,
                    "TFLOPS": tflops,
                }
                print(result)
                json.dumps([row["signature"], result], allow_nan=False)
                row.update(result, ok=True)
            except Exception as e:
                row.pop("signature", None)
                row["error"] = str(e)
                print(f"Failed to run benchmark for input tensor. Error: {e}")
            input_tensor = None
        file_name = self.op_name + ".json"
        file_path = os.path.join(results_path, file_name)
        _atomic_json_dump(file_path, results)
