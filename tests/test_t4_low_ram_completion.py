"""Unit tests for T4 (sm_75 / low-RAM) completion precision and streaming loads."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import easydict  # noqa: F401
except ModuleNotFoundError:
    _edict_mod = types.ModuleType("easydict")
    class _EasyDict(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    _edict_mod.EasyDict = _EasyDict
    sys.modules["easydict"] = _edict_mod

from supratex.inference.checkpoint import load_completion_state_dict
from supratex.inference.pipeline import _low_vram_completion_weight_dtype
from supratex.models.interleaved_flow_transformer import InterleavedFlowTransformer
from supratex.pipelines.observation_guided_completion import (
    build_completion_model,
    expected_completion_dtypes,
    select_autocast_dtype,
)


def _tiny_config() -> dict:
    mean = [0.1] * 32
    std = [1.2] * 32
    return {
        "models": {
            "denoiser": {
                "name": "InterleavedFlowTransformer",
                "args": {
                    "resolution": 16,
                    "in_channels": 64,
                    "out_channels": 32,
                    "model_channels": 48,
                    "cond_channels": 0,
                    "num_blocks": 2,
                    "num_heads": 4,
                    "mlp_ratio": 2.0,
                    "rope_freq": [1, 10000],
                    "dtype": "float32",
                    "use_checkpoint": False,
                    "checkpoint_group_size": 2,
                    "share_mod": True,
                    "qk_rms_norm": True,
                    "partial_mean": mean,
                    "partial_std": std,
                    "pbr_mean": mean,
                    "pbr_std": std,
                    "direct_modulation_broadcast": True,
                    "refinement_indices": [],
                    "allow_test_config": True,
                    "_test_tiny": True,
                },
            }
        }
    }


class T4CompletionTests(unittest.TestCase):
    def test_select_autocast_dtype_picks_fp16_for_turing_and_bf16_for_ampere_plus(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)):
                self.assertEqual(select_autocast_dtype(torch.device("cuda:0")), torch.float16)
            for cap in ((8, 0), (8, 6), (8, 9), (9, 0)):
                with mock.patch.object(torch.cuda, "get_device_capability", return_value=cap):
                    self.assertEqual(select_autocast_dtype(torch.device("cuda:0")), torch.bfloat16)

    def test_low_vram_weight_dtype_auto_triggers_on_t4_and_stays_none_on_l4_or_3090(self):
        def fake_props(major: int, minor: int, gib: int):
            return types.SimpleNamespace(major=major, minor=minor, total_memory=gib * 1024 ** 3)

        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "current_device", return_value=0):
            # Free Colab T4: sm_75, 15 GiB VRAM, 12.7 GiB RAM -> fp16
            with mock.patch.dict("os.environ", {}, clear=False), \
                    mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props(7, 5, 15)), \
                    mock.patch("supratex.inference.pipeline._system_ram_bytes", return_value=13 * 1024 ** 3):
                self.assertEqual(_low_vram_completion_weight_dtype(torch, "cuda"), torch.float16)

            # Colab L4 / RTX 3090: sm_89 / sm_86, 24 GiB VRAM, 53 GiB RAM -> unchanged fp32 (None)
            with mock.patch.dict("os.environ", {}, clear=False), \
                    mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props(8, 9, 24)), \
                    mock.patch("supratex.inference.pipeline._system_ram_bytes", return_value=53 * 1024 ** 3):
                self.assertIsNone(_low_vram_completion_weight_dtype(torch, "cuda"))

            # Explicit override works
            with mock.patch.dict("os.environ", {"SUPRATEX_COMPLETION_DTYPE": "fp32"}), \
                    mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props(7, 5, 15)):
                self.assertIsNone(_low_vram_completion_weight_dtype(torch, "cuda"))
            with mock.patch.dict("os.environ", {"SUPRATEX_COMPLETION_DTYPE": "bf16"}):
                self.assertEqual(_low_vram_completion_weight_dtype(torch, "cuda"), torch.bfloat16)

    def test_streaming_fp16_safetensors_load_preserves_norms_and_buffers_in_fp32(self):
        cfg = _tiny_config()
        fp32_model = InterleavedFlowTransformer(**cfg["models"]["denoiser"]["args"])
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "denoiser.safetensors"
            save_file(fp32_model.state_dict(), str(ckpt))

            cast_dtypes = expected_completion_dtypes(cfg, torch.float16)
            self.assertIsNotNone(cast_dtypes)
            self.assertEqual(cast_dtypes["blocks.0.self_attn.to_qkv.weight"], torch.float16)
            self.assertEqual(cast_dtypes["blocks.0.mlp.mlp.0.weight"], torch.float16)
            self.assertEqual(cast_dtypes["blocks.0.modulation"], torch.float32)
            self.assertEqual(cast_dtypes["blocks.0.self_attn.q_rms_norm.gamma"], torch.float32)
            self.assertEqual(cast_dtypes["input_layer.weight"], torch.float32)
            self.assertEqual(cast_dtypes["out_layer.weight"], torch.float32)
            self.assertEqual(cast_dtypes["partial_mean"], torch.float32)

            state = load_completion_state_dict(ckpt, cast_dtypes=cast_dtypes)
            self.assertEqual(state["blocks.0.self_attn.to_qkv.weight"].dtype, torch.float16)
            self.assertEqual(state["partial_mean"].dtype, torch.float32)

            loaded = build_completion_model(cfg, state, assign_weights=True, weight_dtype=torch.float16)
            self.assertEqual(loaded.dtype, torch.float16)
            self.assertEqual(loaded.blocks[0].self_attn.to_qkv.weight.dtype, torch.float16)
            self.assertEqual(loaded.blocks[0].mlp.mlp[2].weight.dtype, torch.float16)
            self.assertEqual(loaded.out_layer.weight.dtype, torch.float32)
            self.assertFalse(loaded.blocks[0].self_attn.rope.freqs.is_meta)

    def test_texturing_cli_accepts_steps_and_resolution(self):
        spec = importlib.util.spec_from_file_location("texturing_t4_cli", ROOT / "texturing.py")
        texturing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(texturing)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inp = root / "in"
            inp.mkdir()
            for name in ("geometry.npz", "camera.json", "condition_rgba.png", "albedo.png", "mra.png"):
                (inp / name).write_text("x")
            out = root / "out.glb"
            args = texturing.parse_args([
                "--pretrained", "team/legacy",
                "--input-dir", str(inp),
                "--output", str(out),
                "--steps", "12",
                "--resolution", "512",
                "--optimization", "sprint",
                "--texture-size", "2048",
                "--decimation-target", "50000",
            ])
            self.assertEqual((args.steps, args.resolution, args.optimization, args.texture_size, args.decimation_target),
                             (12, 512, "sprint", 2048, 50000))


if __name__ == "__main__":
    unittest.main()
