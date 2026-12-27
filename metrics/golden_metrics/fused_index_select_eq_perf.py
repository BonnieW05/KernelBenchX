import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_index_select_eq import fused_index_select_eq
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('fused_index_select_eq', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 24)]

    def to_cuda(self, input_size):
        dtype = self.dtype or torch.float32
        input_tensor = torch.randn((input_size, 128), device='cuda', dtype=dtype)
        dim = 0
        index_length = max(1, input_size // 8)
        index = torch.randint(0, input_size, (index_length,), device='cuda', dtype=torch.long)
        other = 0.0
        selected_numel = index_length * 128
        return (input_tensor, dim, index, other, selected_numel)
    
    def call_op(self, input_tuple):
        input_tensor, dim, index, other, _ = input_tuple
        return fused_index_select_eq(input_tensor, dim, index, other)
    
    def get_gbps(self, input_tuple, runtime):
        input_tensor, _, index, _, selected_numel = input_tuple
        input_bytes = selected_numel * input_tensor.element_size()
        output_bytes = selected_numel * 1
        total_bytes = input_bytes + index.numel() * index.element_size() + output_bytes
        return total_bytes / (runtime / 1000) / 1e9
    
    def get_tflops(self, input_tuple, runtime):
        _, _, _, _, selected_numel = input_tuple
        return selected_numel / (runtime / 1000) / 1e12


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
