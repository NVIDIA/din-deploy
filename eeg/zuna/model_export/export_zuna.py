# SPDX-License-Identifier: Apache-2.0
"""Export the ZUNA 1.1 EEG encoder and diffusion decoder to ONNX."""

import argparse
import json
import uuid
from pathlib import Path

import onnx
import torch
from huggingface_hub import hf_hub_download
from model import Decoder, Encoder, build_model
from safetensors.torch import load_file

MODEL_ID = "Zyphra/ZUNA1.1"
# No FP16: activations in the first decoder feed-forward layer reach 6e5 and overflow.
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_model(dtype=torch.float32):
    config = json.loads(Path(hf_hub_download(MODEL_ID, "config.json")).read_text())["model"]
    weights = load_file(hf_hub_download(MODEL_ID, "model-00001-of-00001.safetensors"))
    model = build_model(config)
    model.load_state_dict({key.removeprefix("model."): value for key, value in weights.items()}, strict=True)
    # Norms, residuals and RoPE stay in FP32, as upstream; only the linear layers change precision.
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            module.to(dtype)
    return model, config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="fp32")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    # Written again last, so an interrupted export has no metadata and does not load.
    (args.output / "metadata.json").unlink(missing_ok=True)
    model, config = load_model(DTYPES[args.dtype])

    count, features = 96, config["input_dim"]
    values = torch.zeros(1, count, features)
    positions = torch.zeros(count, 4, dtype=torch.int64)
    tokens = torch.export.Dim("tokens", min=2, max=config["encoder_sliding_window"] // 2)
    exports = {
        "encoder": (Encoder(model), (values, positions), ({1: tokens}, {0: tokens})),
        "decoder": (
            Decoder(model),
            # torch.export merges inputs that share a tensor, so sample and latent must be distinct.
            (values, values.clone(), positions, torch.ones(1)),
            ({1: tokens}, {1: tokens}, {0: tokens}, None),
        ),
    }
    for name, (module, inputs, dynamic_shapes) in exports.items():
        path = args.output / f"{name}.onnx"
        with torch.inference_mode():
            torch.onnx.export(
                module.eval(),
                inputs,
                path,
                dynamo=True,
                opset_version=23,
                external_data=True,
                input_names=module.input_names,
                output_names=module.output_names,
                dynamic_shapes=dynamic_shapes,
            )
        onnx.checker.check_model(str(path))

    metadata = {
        "model_id": MODEL_ID,
        "export_id": uuid.uuid4().hex,
        "dtype": args.dtype,
        "sample_rate": 256,
        "samples_per_token": features,
        "max_time_tokens": config["max_seqlen"],
        # The encoder interleaves one register per token. Up to this count upstream's sliding window masks nothing.
        "max_tokens": config["encoder_sliding_window"] // 2,
        "position_bins": 100,
        "position_limit_m": 0.12,
        "signal_scale": 10.0,
        "noise_sigma": config["stft_global_sigma"],
        "diffusion_steps": 50,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
