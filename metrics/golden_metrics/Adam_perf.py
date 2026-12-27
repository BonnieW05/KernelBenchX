import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Optimizer.Adam import Adam
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('Adam', dtype=dtype, is_backward=is_backward, **kwargs)
        self.lr = 0.001
        self.betas = (0.9, 0.999)
        self.eps = 1e-8
        self.weight_decay = 0

    def get_input_tensors(self):
        # Fixed v2 trial grid aligned with AdamW / SGD / Lion / RMSProp, lazily allocated on CUDA.
        self.input_tensors = [2 ** i for i in range(10, 27)]

    def to_cuda(self, size):
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        param = torch.rand(size, device='cuda', dtype=dtype, requires_grad=True)
        param.grad = torch.rand_like(param)
        self._optimizer = Adam(
            [param],
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
        )
        # Pre-allocate internal moment buffers outside timed step().
        self._optimizer.step()
        return [param]

    def make_reset_fn(self, input_params):
        tensor_snaps = []
        scalar_snaps = []
        for param in input_params:
            tensor_snaps.append((param.data, param.data.clone()))
            if param.grad is not None:
                tensor_snaps.append((param.grad.data, param.grad.data.clone()))
        state_map = getattr(self._optimizer, "state", None)
        if isinstance(state_map, dict):
            for st in state_map.values():
                if isinstance(st, dict):
                    for k, v in list(st.items()):
                        if isinstance(v, torch.Tensor):
                            tensor_snaps.append((v, v.detach().clone()))
                        elif isinstance(v, (int, float)):
                            scalar_snaps.append((st, k, v))

        def _reset():
            for dst, src in tensor_snaps:
                dst.copy_(src)
            for d, k, val in scalar_snaps:
                d[k] = val

        return _reset

    def call_op(self, input_params):
        self._optimizer.step()

    def get_gbps(self, input_params, runtime):
        total_bytes = 0
        for param in input_params:
            numel = param.numel()
            total_bytes += numel * (4*4 + 3*4)  # 28 bytes/element
        return total_bytes / (runtime / 1000) / 1e9

    def get_tflops(self, input_params, runtime):
        total_flops = 0
        for param in input_params:
            numel = param.numel()
            total_flops += numel * 10
        return total_flops / (runtime / 1000) / 1e12


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
