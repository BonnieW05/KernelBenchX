import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Math.mul import mul
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('mul', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 28)]

    def to_cuda(self, size):
        dtype = self.dtype or torch.float32
        input_tensor = torch.rand(size, device='cuda', dtype=dtype)
        other_tensor = torch.rand(size, device='cuda', dtype=dtype)
        return (input_tensor, other_tensor)
    
    def call_op(self, input_tensor_tuple):
        return mul(input_tensor_tuple[0], input_tensor_tuple[1])
    
    def get_gbps(self, input_tensor_tuple, runtime):
        input1, input2 = input_tensor_tuple
        element_size = input1.element_size()
        total_bytes = (input1.numel() + input2.numel() + input1.numel()) * element_size
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tensor_tuple, runtime):
        flops = input_tensor_tuple[0].numel()  # 1 FLOP per element-wise multiplication
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
