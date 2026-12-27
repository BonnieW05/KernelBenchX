import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Optimizer.SGD import sgd_step
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('SGD', dtype=dtype, is_backward=is_backward, **kwargs)
        
    def get_input_tensors(self):
        # Fixed v2 trial grid, independent of transient free memory.
        self.input_tensors = [2 ** i for i in range(10, 27)]

    def to_cuda(self, input_tuple):
        size = input_tuple
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        param = torch.randn(size, device='cuda', dtype=dtype)
        grad = torch.randn(size, device='cuda', dtype=dtype)
        momentum_buffer = torch.zeros(size, device='cuda', dtype=dtype)
        return (param, grad, momentum_buffer)

    def make_reset_fn(self, input_tuple):
        return self.snapshot_tensors(input_tuple)
        
    def call_op(self, input_tuple):
        param, grad, momentum_buffer = input_tuple
        return sgd_step(param, grad, momentum_buffer)

    def get_gbps(self, input_tuple, runtime):
        param, grad, momentum_buffer = input_tuple
        num_elements = param.numel()
        # Read: param, grad, momentum_buffer; Write: param, momentum_buffer
        total_bytes = num_elements * 5 * param.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        param, grad, momentum_buffer = input_tuple
        num_elements = param.numel()
        # Basic SGD with momentum: ~6 operations per element
        flops = num_elements * 6
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS
    


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
