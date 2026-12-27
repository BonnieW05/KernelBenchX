import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.MatrixMultiply.matrix_multiply_and_row_dot import matrix_multiply_and_row_dot
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('matrix_multiply_and_row_dot', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [128 * k for k in range(2, 33)]

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        A = torch.rand((size, size), device='cuda', dtype=dtype)
        B = torch.rand((size, size), device='cuda', dtype=dtype)
        C = torch.rand((size, size), device='cuda', dtype=dtype)
        return (A, B, 1.0, 1.0, C)
    
    def call_op(self, input_tuple):
        A, B, alpha, beta, C = input_tuple
        return matrix_multiply_and_row_dot(A, B, alpha, beta, C)
    
    def get_gbps(self, input_tuple, runtime):
        A, B, _, _, C = input_tuple
        total_bytes = (A.numel() + B.numel() + C.numel() + 1) * A.element_size()
        GBPS = (total_bytes / 1e9) / (runtime / 1000)
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        A, B, _, _, _ = input_tuple
        n, m = A.shape
        _, p = B.shape
        
        flops = 2 * n * m * p + 3 * n * p + 2*p
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
