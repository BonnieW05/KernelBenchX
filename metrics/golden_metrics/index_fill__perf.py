import sys
import os
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from kernelbenchx.Index.index_fill_ import index_fill_
from performance_utils import Performance_Metrics, do_bench_config

import torch
import triton
import triton.language as tl

class performance_metrics(Performance_Metrics):
    def __init__(self, dtype=None, is_backward=False, **kwargs):
        super().__init__('index_fill_', dtype=dtype, is_backward=is_backward, **kwargs)

    def get_input_tensors(self):
        self.input_tensors = [2 ** i for i in range(12, 24)]
        self.input_tensors.extend([(1024, 1024)])

    def to_cuda(self, size):
        dtype = self.dtype if self.dtype is not None else torch.get_default_dtype()
        x = torch.randn(size, device='cuda', dtype=dtype)
        dim = 0
        rows = x.size(dim)
        index = torch.randint(0, rows, (rows // 2,), device='cuda', dtype=torch.long)
        value = 1.0
        return (dim, x, index, value)

    def make_reset_fn(self, input_tuple):
        _, x, _, _ = input_tuple
        return self.snapshot_tensors((x,))
    
    def call_op(self, input_tuple):
        dim, x, index, value = input_tuple
        return index_fill_(dim, x, index, value)
    
    def get_gbps(self, input_tuple, runtime):
        dim, x, index, value = input_tuple
        writes = index.numel() * (x.numel() // x.size(dim))
        total_bytes = index.numel() * index.element_size() + writes * x.element_size()
        GBPS = total_bytes / (runtime / 1000) / 1e9
        return GBPS
    
    def get_tflops(self, input_tuple, runtime):
        dim, x, index, value = input_tuple
        operations = index.numel() * (x.numel() // x.size(dim))
        TFLOPS = operations / (runtime / 1000) / 1e12
        return TFLOPS

if __name__ == '__main__':
    op_perf = performance_metrics()
    op_perf.get_input_tensors()
    op_perf.get_do_bench_config()
    op_perf.run_benchmark()
