import torch

def invert_matrix_lu(A, *, pivot=True, out=None):
    """
    Computes the inverse of a square matrix using LU decomposition.

    Parameters:
        A (Tensor): A square invertible matrix.
        pivot (bool, optional): Whether to use partial pivoting (default: True).
        out (Tensor, optional): An output tensor to store the result (default: None).

    Returns:
        Tensor: The inverse of matrix A.
    """
    P, L, U = torch.linalg.lu(A, pivot=pivot)
    rhs = P.mT if pivot else torch.eye(A.size(-1), device=A.device, dtype=A.dtype).expand_as(A)
    Y = torch.linalg.solve_triangular(L, rhs, upper=False, unitriangular=True)
    A_inv = torch.linalg.solve_triangular(U, Y, upper=True)
    if out is not None:
        out.copy_(A_inv)
        return out
    return A_inv

##################################################################################################################################################


import torch
import sys
import os
sys.path.append(os.path.abspath("utils"))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../utils")))
from data_utils import rand_tensor

def test_invert_matrix_lu():
    results = {}

    # Test case 1: Basic test with pivot=True
    A1 = torch.tensor([[4.0, 3.0], [6.0, 3.0]], device='cuda')
    results["test_case_1"] = invert_matrix_lu(A1)

    # Test case 2: Basic test with pivot=False
    A2 = torch.tensor([[4.0, 3.0], [6.0, 3.0]], device='cuda')
    results["test_case_2"] = invert_matrix_lu(A2, pivot=False)

    # Test case 3: Larger matrix with pivot=True
    A3 = torch.tensor([[7.0, 2.0, 1.0], [0.0, 3.0, -1.0], [-3.0, 4.0, 2.0]], device='cuda')
    results["test_case_3"] = invert_matrix_lu(A3)

    # Test case 4: Larger matrix with pivot=False
    A4 = torch.tensor([[7.0, 2.0, 1.0], [0.0, 3.0, -1.0], [-3.0, 4.0, 2.0]], device='cuda')
    results["test_case_4"] = invert_matrix_lu(A4, pivot=False)

    for mode in ("standard", "outlier"):
        outs = []
        for n in (8, 16):
            x = rand_tensor((n, n), dtype=torch.float64, mode=mode, outlier_prob=0.001, outlier_scale=10.0)
            A = x * 0.1 + torch.eye(n, device="cuda", dtype=torch.float64) * 3.0
            outs.append(invert_matrix_lu(A, pivot=True))
            outs.append(invert_matrix_lu(A, pivot=False))
        results[f"test_random_{mode}"] = outs

    return results


if __name__ == "__main__":
    test_results = test_invert_matrix_lu()
