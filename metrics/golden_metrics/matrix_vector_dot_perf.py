import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.MatrixMultiply.matrix_vector_dot import matrix_vector_dot
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=torch.float32, is_backward=False, **kwargs):
        super().__init__('matrix_vector_dot', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(6, 16)]

    def to_cuda(self, n):
        dtype = self.dtype or torch.float32
        A = torch.rand(n, n, device='cuda', dtype=dtype)
        x = torch.rand(n, device='cuda', dtype=dtype)
        y = torch.rand(n, device='cuda', dtype=dtype)
        return (A, x, y)

    def make_reset_fn(self, input_tensors):
        _, _, y = input_tensors
        return self.snapshot_tensors((y,))
    
    def call_op(self, input_tensors):
        A, x, y = input_tensors
        return matrix_vector_dot(A, x, y, alpha=1.0, beta=1.0)
    
    def get_gbps(self, input_tensors, runtime):
        A, x, y = input_tensors
        element_size = A.element_size()
        total_bytes = (A.numel() + x.numel() + 2 * y.numel() + 1) * element_size
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tensors, runtime):
        A, x, y = input_tensors
        n, m = A.shape
        total_flops = 2*n*m + 3*n + (2*n - 1)
        TFLOPS = total_flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
