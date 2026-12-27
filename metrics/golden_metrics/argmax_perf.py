import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Reduce.argmax import argmax
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, dim=0, **kwargs):
        super().__init__('argmax', dtype=dtype, is_backward=is_backward, **kwargs)
        self.dim = dim

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 29)]
        self.input_tensors.extend([(1024, 1024), (64, 128, 128)])

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        return torch.rand(size, device='cuda', dtype=dtype)
    
    def call_op(self, input_tensor):
        return argmax(input_tensor, dim=self.dim, keepdim=False)
    
    def get_gbps(self, input_tensor, runtime):
        input_bytes = input_tensor.numel() * input_tensor.element_size()
        output_numel = input_tensor.numel() // input_tensor.shape[self.dim]
        output_bytes = output_numel * 8
        total_bytes = input_bytes + output_bytes
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tensor, runtime):
        FLOPS = input_tensor.numel()
        TFLOPS = FLOPS / (runtime / 1000) / 1e12
        return TFLOPS
    


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
