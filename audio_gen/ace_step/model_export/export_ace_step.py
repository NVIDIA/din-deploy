# SPDX-License-Identifier: Apache-2.0
"""Export ACE-Step 1.5 Turbo text-to-music to ONNX."""

import argparse
import json
import shutil
import uuid
from pathlib import Path

import onnx
import torch
from model import (
    MODEL_ID,
    REVISION,
    TEXT_ENCODER,
    AudioDecoder,
    ConditionEncoder,
    Transformer,
    download,
    load_dit,
    load_silence,
    load_text_encoder,
    load_vae,
)

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# The eight Turbo timesteps for shift 3, t = 3s / (1 + 2s) with s = 1, 7/8, ..., 1/8.
TIMESTEPS = [3 * s / (8 + 2 * s) for s in range(8, 0, -1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=DTYPES, default="fp32", help="The audio decoder always stays in FP32")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    root = download()
    dtype = DTYPES[args.dtype]
    silence = load_silence(root)
    model = load_dit(root, dtype)

    text_tokens = torch.export.Dim("text_tokens", min=2, max=256)
    lyric_tokens = torch.export.Dim("lyric_tokens", min=2, max=2048)
    condition_tokens = torch.export.Dim("condition_tokens", min=2, max=256 + 1 + 2048)
    # The transformer merges two latent frames into one token, so its length must be even.
    frame_pairs = torch.export.Dim("frame_pairs", min=2, max=silence.shape[1] // 2)
    latent_frames = torch.export.Dim("latent_frames", min=2, max=silence.shape[1])
    exports = {
        "condition_encoder": (
            lambda: ConditionEncoder(load_text_encoder(root, dtype), model, silence),
            (torch.zeros(1, 64, dtype=torch.int64), torch.ones(1, 48, dtype=torch.int64)),
            ({1: text_tokens}, {1: lyric_tokens}),
        ),
        "transformer": (
            lambda: Transformer(model, silence),
            (torch.zeros(1, 250, 64), torch.ones(1), torch.zeros(1, 113, 2048)),
            ({1: 2 * frame_pairs}, None, {1: condition_tokens}),
        ),
        "audio_decoder": (
            lambda: AudioDecoder(load_vae(root)),
            (torch.zeros(1, 64, 64),),
            ({1: latent_frames},),
        ),
    }
    # Written again last, so an interrupted export has no metadata and does not load.
    (args.output / "metadata.json").unlink(missing_ok=True)
    for name, (build, inputs, dynamic_shapes) in exports.items():
        path = args.output / f"{name}.onnx"
        module = build().eval()
        with torch.inference_mode():
            torch.onnx.export(
                module,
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

    shutil.copyfile(root / TEXT_ENCODER / "tokenizer.json", args.output / "tokenizer.json")
    metadata = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "export_id": uuid.uuid4().hex,
        "dtype": args.dtype,
        "sample_rate": 48000,
        "samples_per_frame": 1920,
        "latent_channels": silence.shape[2],
        "condition_channels": model.config.hidden_size,
        "max_frames": silence.shape[1],
        "max_text_tokens": 256,
        "max_lyric_tokens": 2048,
        "timesteps": TIMESTEPS,
        "wavelet_low_scale": 0.05,
        "wavelet_high_scale": 0.02,
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
