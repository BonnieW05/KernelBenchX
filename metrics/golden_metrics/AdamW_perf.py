import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.append(os.path.join(repo_root, 'data'))

from kernelbenchx.Optimizer.AdamW import adamw_step
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('AdamW', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        # Fixed v2 trial grid, independent of transient free memory.
        self.input_tensors = [2 ** i for i in range(10, 27)]
        self.input_tensors.extend([(1024, 1024)])

    def to_cuda(self, input_tuple):
        size = input_tuple
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        param = torch.randn(size, device='cuda', dtype=dtype)
        grad = torch.randn(size, device='cuda', dtype=dtype)
        exp_avg = torch.zeros(size, device='cuda', dtype=dtype)
        exp_avg_sq = torch.zeros(size, device='cuda', dtype=dtype)
        return (param, grad, exp_avg, exp_avg_sq, 1)

    def make_reset_fn(self, input_tuple):
        param, grad, exp_avg, exp_avg_sq, _ = input_tuple
        return self.snapshot_tensors((param, grad, exp_avg, exp_avg_sq))
    
    def call_op(self, input_tuple):
        param, grad, exp_avg, exp_avg_sq, step = input_tuple
        return adamw_step(param, grad, exp_avg, exp_avg_sq, step)
    
    def get_gbps(self, input_tuple, runtime):
        param, grad, exp_avg, exp_avg_sq, step = input_tuple
        num_elements = param.numel()
        total_bytes = num_elements * 7 * param.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        param, grad, exp_avg, exp_avg_sq, step = input_tuple
        num_elements = param.numel()
        flops = num_elements * 10
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
