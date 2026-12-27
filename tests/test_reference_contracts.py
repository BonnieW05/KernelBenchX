"""CPU checks independent of the archived GPU timings and generated solutions."""
import ast
import json
from pathlib import Path
import re
import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/kernelbenchx"


def reference(name):
    path, = DATA.glob(f"*/{name}.py")
    namespace = {}
    exec(path.read_text().split("#" * 146)[0], namespace)
    return namespace[name]


def signature(function):
    for arg in ast.walk(function.args):
        if isinstance(arg, ast.arg):
            arg.annotation = None
    return function.name, ast.dump(function.args)


class TaskSignatures(unittest.TestCase):
    def test_all_public_signatures(self):
        tasks = json.loads((ROOT / "data/kernelbenchx_v1.json").read_text())
        self.assertEqual(len({t["file"] for t in tasks}), 176)
        for task in tasks:
            with self.subTest(path=task["file"]):
                src = (DATA / task["file"]).read_text().split("#" * 146)[0]
                functions = [f for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)]
                header = re.sub(r"^def\s+", "", task["func_inputs"].strip())
                depth = 0
                for i in range(header.index("("), len(header)):
                    depth += (header[i] == "(") - (header[i] == ")")
                    if not depth:
                        break
                advertised = ast.parse("def " + header[:i+1] + ": pass").body[0]
                self.assertEqual(signature(functions[-1]), signature(advertised))


@unittest.skipUnless(torch is not None, "requires PyTorch")
class ReferenceMath(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([-3., -1., 0., 1., 3.])
        self.close = torch.testing.assert_close

    def test_activations(self):
        buf = self.x.clone()
        self.assertIs(reference("selu")(buf, inplace=True), buf)
        self.close(buf, F.selu(self.x))
        for mode in ("none", "tanh"):
            value = F.gelu(self.x, approximate=mode)
            for name in ("fused_gelu_min", "min_gelu"):
                f = reference(name)
                self.close(f(self.x, approximate=mode), value.min())
                self.close(f(self.x, dim=0, approximate=mode), value.min(dim=0))
            for name in ("fused_sub_gelu", "fused_add_gelu"):
                f = reference(name)
                out = torch.empty_like(self.x)
                self.assertIs(f(self.x, 0., approximate=mode, out=out), out)
                self.close(out, value)
        self.close(reference("fused_softplus_linear")(self.x[:, None], torch.ones(1, 1),
                                                     beta=100), F.softplus(self.x[:, None], beta=100))

    def test_fusions(self):
        x = torch.tensor([[[1., 2.], [3., 4.]]])
        other = torch.full_like(x, 3)
        f = reference("fused_bmm_rmsnorm_gelu_dropout_sub")
        self.close(f(x, x, other, 2, training=False), F.gelu(F.rms_norm(x @ x, (2,))) - other)
        y = self.x.reshape(1, 1, 1, -1)
        w = torch.ones(1, 1, 1, 1)
        self.close(reference("fused_silu_layer_norm_conv2d")(y, torch.tensor([2.]), w),
                   F.silu(2 * F.layer_norm(y, y.shape[1:])))
        self.close(reference("fused_tile_exp")(x, (2, 3)), torch.tile(x, (2, 3)).exp())
        self.close(reference("fused_sum_std")(x, dim=1), x.sum(1).std())
        self.close(reference("fused_sum_std")(x, dim=1, keepdim=True),
                   x.sum(1, keepdim=True).std(keepdim=True))
        loss = reference("fused_cosine_embedding_loss_with_normalization")
        self.close(loss(x[0], x[0], torch.tensor([1, -1]), margin=.25, reduction="none"),
                   torch.tensor([0., .75]))
        self.close(reference("normalize_pairwise_distance")(x, x, eps_distance=.1),
                   F.normalize(F.pairwise_distance(x, x, eps=.1), dim=1))

    def test_pivoting_and_rectangular(self):
        # A non-self-inverse permutation distinguishes P from its transpose.
        a = torch.eye(3).roll(1, 0)
        b = torch.tensor([1., 2., 3.])
        self.close(reference("fused_lu_solve")(a, b), a.T @ b)
        self.close(reference("invert_matrix_lu")(a), a.T)
        a = torch.tensor([[0., 2.], [2., 1.]])
        self.close(a @ reference("solve_symmetric_ldl")(a, b[:2]), b[:2])
        rect = torch.tensor([[1., 2., 0.], [0., 1., 3.]])
        self.close(reference("pseudoinverse_svd")(rect), torch.linalg.pinv(rect))
        self.close(reference("symmetric_matrix_vector_norm")(a, b[:2], 2., .5),
                   (2 * (a @ b[:2]) + .5 * b[:2]).norm())
        self.close(reference("spectral_norm_eig")(rect[:, :2]),
                   torch.linalg.matrix_norm(rect[:, :2], 2))
        batch = torch.stack([rect[:, :2], a])
        self.close(reference("matrix_power_eig")(batch, 3), batch @ batch @ batch)
        for name in ("fused_svd_reconstruct", "low_rank_svd_approximation"):
            z = rect + 1j * rect
            self.close(reference(name)(z, *([2] if name.startswith("low") else [])), z)

    def test_output_contracts(self):
        x = self.x.abs()
        for name, args in [
            ("sqrt_tanh", (x,)), ("airy_ai", (x,)), ("chebyshev_polynomial_t", (x, 2)),
            ("polygamma", (1, x + 1)), ("fused_conv2d_add", (x.view(1,1,1,5), torch.ones(1,1,1,1))),
            ("fused_exp_mean", (x,)), ("fused_add_mean", (x, x)),
            ("fused_repeat_interleave_log_softmax", (x, 2)), ("fftn", (x,)),
            ("fused_gelu_conv2d", (x.view(1,1,1,5), torch.ones(1,1,1,1))),
        ]:
            with self.subTest(task=name):
                f = reference(name)
                expected = f(*args)
                out = torch.full_like(expected, float("nan"))
                self.assertIs(f(*args, out=out), out)
                self.close(out, expected)
        self.assertEqual(reference("fused_exp_mean")(x, dtype=torch.float64).dtype, torch.float64)

    def test_lu_with_pivoting(self):
        a = torch.eye(3).roll(1, 0)
        p, lower, upper = reference("lu")(a, pivot=True)
        self.close(p @ lower @ upper, a)
        self.close(reference("determinant_lu")(a, pivot=True), torch.linalg.det(a))
        self.close(reference("invert_matrix_lu")(a, pivot=True), torch.linalg.inv(a))

    def test_writes_and_defaults(self):
        x = self.x.clone()
        self.close(reference("fused_relu_sqrt")(x, inplace=True), self.x.relu().sqrt())
        self.close(x, self.x.relu().sqrt())
        y = self.x.clone()
        dot = reference("matrix_vector_dot")(torch.eye(5), self.x, y, 2., .5)
        self.close(y, self.x * 2.5)
        self.close(dot, torch.dot(self.x * 2.5, self.x))
        x = self.x.view(1, 1, 1, 5)
        weight = torch.ones(1, 1, 1, 1)
        result = reference("fused_dropout_relu_batch_norm_conv2d")(x, weight, training=False)
        self.close(result, F.batch_norm(x, None, None, training=True).relu())
        z = self.x.view(1, 5)
        result = reference("fused_layer_norm_relu_linear")(z, torch.eye(5))
        self.close(result, F.layer_norm(z.relu(), (5,)))

    def test_class_axis_and_normalized_shape(self):
        ce = reference("fused_cross_entropy_log_softmax")
        logits = torch.randn(2, 4, 3)
        for target in (torch.randint(4, (2, 3)), logits.softmax(1)):
            expected = F.cross_entropy(logits, target, reduction="none")
            for dim in (0, -1):
                t = target.movedim(1, dim) if target.ndim == 3 else target
                self.close(ce(logits.movedim(1, dim), t, dim, reduction="none"), expected)
        fn = reference("fused_cross_entropy_softmax_layernorm")
        x, y = logits[:, :, 0], torch.tensor([1, 2])
        for shape in (4, [4], (4,), torch.Size([4])):
            out = torch.empty_like(x)
            loss, result = fn(x, y, shape, out=out)
            self.assertIs(result, out)
            self.close(result, F.layer_norm(x.softmax(-1), (4,)))
            self.close(loss, F.cross_entropy(x, y))

    def test_complex_hermitian_power(self):
        fn = reference("matrix_power_eig")
        for dtype in (torch.complex64, torch.complex128):
            a = torch.tensor([[2., 1j], [-1j, 2.]], dtype=dtype)
            self.close(fn(a, 2), a @ a)
            root = fn(a, .5)
            self.close(root @ root, a)
