import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Normalization.batch_norm import batch_norm
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('batch_norm', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [128 * k for k in range(5, 13)]

    def to_cuda(self, H):
        dtype = self.dtype or torch.float32
        W = 128
        C = 32
        N = 32
        input_tensor = torch.randn(N, C, H, W, device='cuda', dtype=dtype)
        running_mean = torch.randn(C, device='cuda', dtype=dtype)
        running_var = torch.abs(torch.randn(C, device='cuda', dtype=dtype)) + 1e-5
        weight = torch.randn(C, device='cuda', dtype=dtype)
        bias = torch.randn(C, device='cuda', dtype=dtype)
        return (input_tensor, running_mean, running_var, weight, bias)

    def call_op(self, input_tuple):
        input_tensor, running_mean, running_var, weight, bias = input_tuple
        return batch_norm(input_tensor, running_mean, running_var, weight, bias, 
                          training=False, momentum=0.1, eps=1e-5)

    def get_gbps(self, input_tuple, runtime):
        input_tensor, running_mean, running_var, weight, bias = input_tuple
        total_bytes = (2 * input_tensor.numel() + 4 * running_mean.numel()) * input_tensor.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS

    def get_tflops(self, input_tuple, runtime):
        input_tensor = input_tuple[0]
        flops = input_tensor.numel() * 4
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
