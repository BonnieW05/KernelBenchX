import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_pairwise_distance_normalize import fused_pairwise_distance_normalize
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('fused_pairwise_distance_normalize', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        # N up to 4096 so fused (4096x4096 = 64 MiB) exceeds L2 cache while staying within 24 GiB VRAM.
        self.input_tensors = [2 ** i for i in range(6, 13)]

    def to_cuda(self, N):
        dtype = self.dtype or torch.float32
        D = 128
        x1 = torch.randn(N, D, device='cuda', dtype=dtype)
        x2 = torch.randn(N, D, device='cuda', dtype=dtype)
        return (x1, x2)
    
    def call_op(self, input_tensor):
        x1, x2 = input_tensor
        return fused_pairwise_distance_normalize(x1, x2)
    
    def get_gbps(self, input_tensor, runtime):
        x1, x2 = input_tensor
        input_bytes = (x1.numel() + x2.numel()) * x1.element_size()
        output_bytes = (x1.size(0) * x2.size(0)) * x1.element_size()
        total_bytes = input_bytes + output_bytes
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tensor, runtime):
        x1, x2 = input_tensor
        N, D = x1.size(0), x1.size(1)
        M = x2.size(0)
        flops = 3 * N * M * D
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
