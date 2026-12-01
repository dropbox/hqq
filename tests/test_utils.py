import os
import tempfile
import unittest
import torch
import torch.nn as nn

from hqq.core.quantize import BaseQuantizeConfig, HQQLinear
from hqq.core.utils import decode_safetensor_type, encode_safetensor_type

try:
    from safetensors.torch import load_file, save_file
except ImportError:
    load_file = None
    save_file = None


class TestSafetensorTypeCodec(unittest.TestCase):
    def test_valid_torch_dtypes_roundtrip(self):
        dtypes = [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float64,
            torch.uint8,
            torch.int8,
            torch.int32,
            torch.int64,
            torch.bool,
        ]
        for dtype in dtypes:
            encoded = encode_safetensor_type(dtype)
            decoded = decode_safetensor_type(encoded, torch.dtype)
            self.assertIs(decoded, dtype)
        self.assertIs(
            decode_safetensor_type(encode_safetensor_type("torch.half"), torch.dtype),
            torch.float16,
        )

    def test_invalid_torch_dtype_rejected(self):
        invalid_values = [
            "",
            "float32",
            "torch.nonexistent_dtype",
            "torch.nn",
            "torch.Tensor",
            "torch.__class__",
            "torch.load",
            "torch.distributed",
            "1 + 1",
            "(__import__('os').system('false'), torch.float32)[1]",
        ]
        for value in invalid_values:
            encoded = encode_safetensor_type(value)
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    decode_safetensor_type(encoded, torch.dtype)

    def test_hqq_linear_state_dict_rejects_malicious_dtype(self):
        cfg = BaseQuantizeConfig(nbits=4, group_size=64)
        src = HQQLinear(
            nn.Linear(128, 128, bias=False),
            cfg,
            compute_dtype=torch.float32,
            device="cpu",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            marker = os.path.join(tmpdir, "executed.txt")
            payload = f"(open({marker!r}, 'w').write('pwned'), torch.float32)[1]"

            for key in ("compute_dtype", "unpack_view_dtype"):
                with self.subTest(key=key):
                    sd = {
                        "layer." + k: v.contiguous()
                        for k, v in src.state_dict().items()
                        if isinstance(v, torch.Tensor)
                    }
                    sd["layer." + key] = encode_safetensor_type(payload)

                    if save_file is not None and load_file is not None:
                        ckpt_path = os.path.join(tmpdir, f"malicious_{key}.safetensors")
                        save_file(sd, ckpt_path)
                        loaded_sd = load_file(ckpt_path)
                    else:
                        loaded_sd = sd

                    class Model(nn.Module):
                        def __init__(self):
                            super().__init__()
                            self.layer = HQQLinear(
                                None,
                                cfg,
                                compute_dtype=torch.float32,
                                device="cpu",
                                initialize=False,
                            )

                    model = Model()
                    with self.assertRaises(ValueError):
                        model.load_state_dict(loaded_sd, strict=False)
                    self.assertFalse(os.path.exists(marker))

    def test_hqq_linear_safetensors_roundtrip(self):
        if save_file is None or load_file is None:
            self.skipTest("safetensors not installed")

        torch.manual_seed(0)
        cfg = BaseQuantizeConfig(nbits=4, group_size=64)
        src = HQQLinear(
            nn.Linear(128, 128, bias=False),
            cfg,
            compute_dtype=torch.float32,
            device="cpu",
        )
        sd = {
            "layer." + k: v.contiguous()
            for k, v in src.state_dict().items()
            if isinstance(v, torch.Tensor)
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "valid.safetensors")
            save_file(sd, ckpt_path)

            class Model(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.layer = HQQLinear(
                        None,
                        cfg,
                        compute_dtype=torch.float32,
                        device="cpu",
                        initialize=False,
                    )

            model = Model()
            result = model.load_state_dict(load_file(ckpt_path), strict=False)
            self.assertEqual(result.missing_keys, [])
            self.assertEqual(result.unexpected_keys, [])
            self.assertIs(model.layer.meta["compute_dtype"], torch.float32)
            self.assertTrue(torch.equal(src.dequantize(), model.layer.dequantize()))


if __name__ == "__main__":
    unittest.main()
