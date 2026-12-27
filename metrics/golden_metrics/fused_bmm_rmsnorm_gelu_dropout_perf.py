import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_bmm_rmsnorm_gelu_dropout import fused_bmm_rmsnorm_gelu_dropout
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('fused_bmm_rmsnorm_gelu_dropout', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [128 * exp for exp in range(2, 20)]

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        B = 32
        input1 = torch.randn(B, size, size, device='cuda', dtype=dtype)
        input2 = torch.randn(B, size, size, device='cuda', dtype=dtype)
        return (input1, input2, size)
    
    def call_op(self, input_tuple):
        input1, input2, normalized_shape = input_tuple
        return fused_bmm_rmsnorm_gelu_dropout(
            input1, input2, 
            normalized_shape=normalized_shape,
            dropout_p=0.1,
            training=True
        )
    
    def get_gbps(self, input_tuple, runtime):
        input1, input2, _ = input_tuple
        output_numel = input1.shape[0] * input1.shape[1] * input2.shape[2]
        total_bytes = (input1.numel() + input2.numel() + output_numel) * input1.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        input1, input2, _ = input_tuple
        B, M, N = input1.shape
        _, _, K = input2.shape
        
        bmm_flops = 2 * B * M * N * K
        total_flops = bmm_flops + 7 * B * M * K
        
        TFLOPS = total_flops / (runtime / 1000) / 1e12
        return TFLOPS

if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
