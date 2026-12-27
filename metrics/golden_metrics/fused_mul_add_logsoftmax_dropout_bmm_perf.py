import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_mul_add_logsoftmax_dropout_bmm import fused_mul_add_logsoftmax_dropout_bmm
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('fused_mul_add_logsoftmax_dropout_bmm', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [128 * i for i in range(5, 20)]

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        B = 32
        M = N = P = size
        input1 = torch.randn(B, M, N, device='cuda', dtype=dtype)
        input2 = torch.randn(B, M, N, device='cuda', dtype=dtype)
        other = torch.randn(B, M, N, device='cuda', dtype=dtype)
        mat2 = torch.randn(B, N, P, device='cuda', dtype=dtype)
        return (input1, input2, other, mat2)
    
    def call_op(self, input_tuple):
        input1, input2, other, mat2 = input_tuple
        return fused_mul_add_logsoftmax_dropout_bmm(
            input1, input2, other, mat2, 
            p=0.5, training=True, inplace=False, dim=-1
        )
    
    def get_gbps(self, input_tuple, runtime):
        input1, input2, other, mat2 = input_tuple
        B, M, N = input1.shape[0], input1.shape[1], input1.shape[2]
        P = mat2.shape[2]
        element_size = input1.element_size()
        
        # Algorithmic boundary bytes transferred (inputs read + final output written)
        input_bytes = (input1.numel() + input2.numel() + other.numel() + mat2.numel()) * element_size
        output_bytes = B * M * P * element_size
        total_bytes = input_bytes + output_bytes
        
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        input1, input2, other, mat2 = input_tuple
        B, M, N = input1.shape[0], input1.shape[1], input1.shape[2]
        P = mat2.shape[2]
        
        # Calculate FLOPs for each operation
        flops_mul = B * M * N
        flops_add = B * M * N
        flops_logsoftmax = 3 * B * M * N  # Estimated 3 FLOPs per element
        flops_dropout = B * M * N
        flops_bmm = 2 * B * M * N * P
        
        total_flops = flops_mul + flops_add + flops_logsoftmax + flops_dropout + flops_bmm
        TFLOPS = total_flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
