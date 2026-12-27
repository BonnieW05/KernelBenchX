import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_add_gelu import fused_add_gelu
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, alpha=1, approximate='none', **kwargs):
        super().__init__('fused_add_gelu', dtype=dtype, is_backward=is_backward, **kwargs)
        self.alpha = alpha
        self.approximate = approximate

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 28)]

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        input_tensor = torch.rand(size, device='cuda', dtype=dtype)
        other_tensor = torch.rand(size, device='cuda', dtype=dtype)
        return (input_tensor, other_tensor)
    
    def call_op(self, input_tuple):
        input_tensor, other_tensor = input_tuple
        return fused_add_gelu(input_tensor, other_tensor, alpha=self.alpha, approximate=self.approximate)
    
    def get_gbps(self, input_tuple, runtime):
        input_tensor, other_tensor = input_tuple
        total_bytes = (input_tensor.numel() + other_tensor.numel() + input_tensor.numel()) * input_tensor.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        input_tensor, other_tensor = input_tuple
        if self.approximate == 'none':
            flops_per_element = 6  # 2 (add) + 4 (gelu)
        elif self.approximate == 'tanh':
            flops_per_element = 14  # 2 (add) + 12 (gelu)
        else:
            raise ValueError(f"Unsupported approximate: {self.approximate}")
        total_flops = input_tensor.numel() * flops_per_element
        TFLOPS = total_flops / (runtime / 1000) / 1e12
        return TFLOPS

if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
