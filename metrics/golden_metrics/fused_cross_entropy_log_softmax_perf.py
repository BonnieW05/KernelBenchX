import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Fusion.fused_cross_entropy_log_softmax import fused_cross_entropy_log_softmax
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('fused_cross_entropy_log_softmax', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 24)]

    def to_cuda(self, batch_size):
        num_classes = 128
        dtype = self.dtype or torch.float32
        input_cuda = torch.randn(batch_size, num_classes, device='cuda', dtype=dtype)
        target_cuda = torch.randint(0, num_classes, (batch_size,), device='cuda', dtype=torch.int64)
        return (input_cuda, target_cuda)
    
    def call_op(self, input_tensor):
        input, target = input_tensor
        return fused_cross_entropy_log_softmax(input, target)
    
    def get_gbps(self, input_tensor, runtime):
        input, target = input_tensor
        input_bytes = input.numel() * input.element_size()
        target_bytes = target.numel() * target.element_size()
        output_bytes = input.element_size()
        total_bytes = input_bytes + target_bytes + output_bytes
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tensor, runtime):
        input, target = input_tensor
        batch_size, num_classes = input.shape
        flops = batch_size * num_classes * 3 + batch_size
        TFLOPS = flops / (runtime / 1000) / 1e12
        return TFLOPS


if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
