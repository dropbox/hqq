import unittest

import torch
import torch.nn.functional as F

from hqq.core.quantize import BaseQuantizeConfig, HQQLinear


def quant_config():
    config = BaseQuantizeConfig(nbits=4, group_size=8)
    config["weight_quant_params"]["optimize"] = False
    return config


class TestFromWeights(unittest.TestCase):
    def test_tensor_bias_and_none(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for has_bias in (False, True):
                    for del_orig in (False, True):
                        with self.subTest(
                            device=device, dtype=dtype, bias=has_bias, del_orig=del_orig
                        ):
                            torch.manual_seed(0)
                            weight = torch.randn(8, 16)
                            bias = torch.randn(8) if has_bias else None
                            weight_before = weight.clone()
                            bias_before = None if bias is None else bias.clone()
                            layer = HQQLinear.from_weights(
                                weight,
                                bias,
                                quant_config(),
                                compute_dtype=dtype,
                                device=device,
                                del_orig=del_orig,
                            )
                            x = torch.randn(3, 16, device=device, dtype=dtype)
                            expected_bias = (
                                None
                                if bias is None
                                else bias.to(device=device, dtype=dtype)
                            )
                            expected = F.linear(x, layer.dequantize())
                            if expected_bias is not None:
                                # HQQ adds bias after the lower-precision matmul.
                                expected = expected + expected_bias
                            torch.testing.assert_close(layer(x), expected)
                            torch.testing.assert_close(weight, weight_before)
                            if has_bias:
                                torch.testing.assert_close(bias, bias_before)
                                torch.testing.assert_close(layer.bias, expected_bias)
                                self.assertFalse(layer.bias.requires_grad)
                            else:
                                self.assertIsNone(layer.bias)

    def test_bias_autograd_is_preserved(self):
        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            for bias_kind in ("tensor", "parameter", "view"):
                for requires_grad in (False, True):
                    for del_orig in (False, True):
                        with self.subTest(
                            device=device,
                            bias_kind=bias_kind,
                            requires_grad=requires_grad,
                            del_orig=del_orig,
                        ):
                            torch.manual_seed(0)
                            weight = torch.randn(8, 16)
                            owner = torch.randn(16 if bias_kind == "view" else 8)
                            if bias_kind == "parameter":
                                owner = torch.nn.Parameter(
                                    owner, requires_grad=requires_grad
                                )
                            else:
                                owner.requires_grad_(requires_grad)
                            bias = owner[::2] if bias_kind == "view" else owner
                            owner_ref = (
                                owner.detach().clone().requires_grad_(requires_grad)
                            )
                            bias_ref = (
                                owner_ref[::2] if bias_kind == "view" else owner_ref
                            )
                            layer = HQQLinear.from_weights(
                                weight,
                                bias,
                                quant_config(),
                                compute_dtype=torch.float32,
                                device=device,
                                del_orig=del_orig,
                            )
                            x = torch.randn(3, 16, device=device, requires_grad=True)
                            x_ref = x.detach().clone().requires_grad_()
                            actual = layer(x)
                            expected = F.linear(
                                x_ref, layer.dequantize().detach(), bias_ref.to(device)
                            )
                            grad_output = torch.randn_like(actual)
                            actual.backward(grad_output)
                            expected.backward(grad_output)
                            torch.testing.assert_close(actual, expected)
                            torch.testing.assert_close(x.grad, x_ref.grad)
                            self.assertEqual(layer.bias.requires_grad, requires_grad)
                            if requires_grad:
                                torch.testing.assert_close(owner.grad, owner_ref.grad)
                            else:
                                self.assertIsNone(owner.grad)


if __name__ == "__main__":
    unittest.main()
