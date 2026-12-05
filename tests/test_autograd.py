import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from hqq.core.quantize import (
    BaseQuantizeConfig,
    HQQLinear,
    HQQMatmulCachedDeq,
    HQQMatmulNoCacheDeq,
    HQQMatmulNoCacheMul,
)


class TestHQQAutograd(unittest.TestCase):
    def test_sparse_bias_backward(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for function in (
                HQQMatmulNoCacheDeq,
                HQQMatmulNoCacheMul,
                HQQMatmulCachedDeq,
            ):
                for shape in ((16,), (3, 16)):
                    with self.subTest(
                        device=device, function=function.__name__, shape=shape
                    ):
                        weight = torch.randn(8, 16, device=device)
                        x = torch.randn(shape, device=device)
                        bias = torch.randn(8, device=device, requires_grad=True)
                        if function is HQQMatmulNoCacheDeq:
                            operation = lambda: weight
                        elif function is HQQMatmulNoCacheMul:
                            operation = lambda x, transpose: x @ (
                                weight.t() if transpose else weight
                            )
                        else:
                            operation = SimpleNamespace(dequantize=lambda: weight)
                        actual = function.apply(x, operation, bias)
                        dense_grad = torch.zeros_like(actual)
                        dense_grad[..., 1] = 2
                        dense_grad[..., 5] = -3
                        actual.backward(dense_grad.to_sparse())
                        self.assertEqual(bias.grad.layout, torch.sparse_coo)
                        expected = (
                            dense_grad if dense_grad.ndim == 1 else dense_grad.sum(0)
                        )
                        torch.testing.assert_close(bias.grad.to_dense(), expected)

    def test_linear_backward_matches_pytorch(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        functions = (HQQMatmulNoCacheDeq, HQQMatmulNoCacheMul, HQQMatmulCachedDeq)
        for device in devices:
            for function in functions:
                for shape in ((16,), (3, 16), (2, 3, 16)):
                    for bias_mode in ("trainable", "frozen", "none"):
                        with self.subTest(
                            device=device,
                            function=function.__name__,
                            shape=shape,
                            bias_mode=bias_mode,
                        ):
                            torch.manual_seed(0)
                            weight = torch.randn(8, 16, device=device)
                            x = torch.randn(shape, device=device, requires_grad=True)
                            bias = (
                                None
                                if bias_mode == "none"
                                else torch.randn(
                                    8,
                                    device=device,
                                    requires_grad=bias_mode == "trainable",
                                )
                            )
                            x_ref = x.detach().clone().requires_grad_()
                            bias_ref = None if bias is None else bias.detach().clone()
                            if bias_ref is not None:
                                bias_ref.requires_grad_(bias.requires_grad)

                            if function is HQQMatmulNoCacheDeq:
                                operation = lambda: weight
                            elif function is HQQMatmulNoCacheMul:
                                operation = lambda x, transpose: x @ (
                                    weight.t() if transpose else weight
                                )
                            else:
                                operation = SimpleNamespace(dequantize=lambda: weight)
                            actual = function.apply(x, operation, bias)
                            expected = F.linear(x_ref, weight, bias_ref)
                            grad_output = torch.randn_like(expected)
                            actual.backward(grad_output)
                            expected.backward(grad_output)

                            torch.testing.assert_close(actual, expected)
                            torch.testing.assert_close(x.grad, x_ref.grad)
                            if bias_mode == "trainable":
                                torch.testing.assert_close(bias.grad, bias_ref.grad)

    def test_hqq_linear_vector_backward(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            with self.subTest(device=device):
                torch.manual_seed(0)
                linear = torch.nn.Linear(16, 8, device=device)
                config = BaseQuantizeConfig(nbits=4, group_size=8)
                config["weight_quant_params"]["optimize"] = False
                layer = HQQLinear(
                    linear,
                    config,
                    compute_dtype=torch.float32,
                    device=device,
                    del_orig=False,
                )
                x = torch.randn(16, device=device, requires_grad=True)
                x_ref = x.detach().clone().requires_grad_()
                bias_ref = linear.bias.detach().clone().requires_grad_()
                actual = layer(x)
                expected = F.linear(x_ref, layer.dequantize().detach(), bias_ref)
                grad_output = torch.randn_like(expected)
                actual.backward(grad_output)
                expected.backward(grad_output)

                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(x.grad, x_ref.grad)
                torch.testing.assert_close(linear.bias.grad, bias_ref.grad)


if __name__ == "__main__":
    unittest.main()
