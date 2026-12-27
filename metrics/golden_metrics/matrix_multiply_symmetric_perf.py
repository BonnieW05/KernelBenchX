import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.MatrixMultiply.matrix_multiply_symmetric import matrix_multiply_symmetric
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('matrix_multiply_symmetric', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [128 * i for i in range(2, 33)]

    def to_cuda(self, n):
        dtype = self.dtype or torch.float32
        A = torch.rand(n, n, device='cuda', dtype=dtype)
        B = torch.rand(n, n, device='cuda', dtype=dtype)
        C = torch.rand(n, n, device='cuda', dtype=dtype)
        return (A, B, C, 1.0, 0.5)

    def call_op(self, input_tuple):
        A, B, C, alpha, beta = input_tuple
        return matrix_multiply_symmetric(A, B, C, alpha, beta)

    def get_gbps(self, input_tuple, runtime):
        A, B, C, alpha, beta = input_tuple
        element_size = A.element_size()
        total_bytes = (A.numel() + B.numel() + 2 * C.numel()) * element_size
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS

    def get_tflops(self, input_tuple, runtime):
        A, B, C, alpha, beta = input_tuple
        n, m = A.shape[0], A.shape[1]
        flops_AB = 2 * n * m * n
        flops_add1 = 3 * n * n
        flops_CCt = 2 * n ** 3
        flops_add2 = 3 * n * n
        total_flops = flops_AB + flops_add1 + flops_CCt + flops_add2
        TFLOPS = total_flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
