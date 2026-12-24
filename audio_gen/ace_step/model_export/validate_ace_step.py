# SPDX-License-Identifier: Apache-2.0
"""Compare exported ACE-Step graphs with the released sampler and audio decoder on the same prompt and noise."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from model import TIMBRE_FRAMES, download, load_dit, load_silence, load_text_encoder, load_vae
from tokenizers import Tokenizer

TEXT = """# Instruction
Fill the audio semantic mask based on the given conditions:

# Caption
warm lo-fi hip hop with soft piano and vinyl crackle

# Metas
- bpm: 82
- timesignature: 4
- keyscale: A minor
- duration: {} seconds
<|endoftext|>
"""
LYRICS = "# Languages\nen\n\n# Lyric\n[Verse]\nCity lights are fading slow\n[Chorus]\nStay with me<|endoftext|>"


def reference(text_ids, lyric_ids, frames, seed):
    root = download()
    model, text_encoder, silence = load_dit(root), load_text_encoder(root), load_silence(root)
    source = silence[:, :frames]
    latent = model.generate_audio(
        text_hidden_states=text_encoder(input_ids=text_ids).last_hidden_state,
        text_attention_mask=torch.ones_like(text_ids, dtype=torch.bool),
        lyric_hidden_states=text_encoder.embed_tokens(lyric_ids),
        lyric_attention_mask=torch.ones_like(lyric_ids, dtype=torch.bool),
        refer_audio_acoustic_hidden_states_packed=silence[:, :TIMBRE_FRAMES],
        refer_audio_order_mask=torch.zeros(1, dtype=torch.int64),
        src_latents=source,
        chunk_masks=torch.ones_like(source, dtype=torch.bool),
        is_covers=torch.zeros(1, dtype=torch.bool),
        silence_latent=silence,
        attention_mask=torch.ones(1, frames),
        seed=seed,
        shift=3.0,
    )["target_latents"]
    return latent, load_vae(root).decode(latent.transpose(1, 2)).sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--duration", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-3, help="Maximum relative RMS error")
    args = parser.parse_args()
    metadata = json.loads((args.model_dir / "metadata.json").read_text())
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    text_ids = torch.tensor([tokenizer.encode(TEXT.format(args.duration)).ids])
    lyric_ids = torch.tensor([tokenizer.encode(LYRICS).ids])
    frames = args.duration * metadata["sample_rate"] // metadata["samples_per_frame"] // 2 * 2

    with torch.inference_mode():
        expected_latent, expected_audio = (value.numpy() for value in reference(text_ids, lyric_ids, frames, args.seed))

    def run(name):
        session = ort.InferenceSession(args.model_dir / f"{name}.onnx", providers=["CPUExecutionProvider"])
        names = [value.name for value in session.get_inputs()]
        return lambda *values: session.run(None, dict(zip(names, values, strict=True)))[0]

    condition = run("condition_encoder")(text_ids.numpy(), lyric_ids.numpy())
    transformer = run("transformer")
    noise = torch.randn((1, frames, 64), generator=torch.Generator().manual_seed(args.seed))
    sample = noise.numpy()
    # The released sampler has no wavelet correction, so this compares the plain Euler steps.
    schedule = [*metadata["timesteps"], 0.0]
    for current, following in zip(schedule, schedule[1:], strict=False):
        velocity = transformer(sample, np.array([current], dtype=np.float32), condition)
        sample = sample - velocity * np.float32(current - following)
    del transformer
    audio = run("audio_decoder")(expected_latent)

    failed = False
    for name, actual, expected in (("latent", sample, expected_latent), ("audio", audio, expected_audio)):
        error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
        failed |= not error <= args.tolerance
        print(f"{name}: shape {actual.shape}, relative RMS error {error:.3g}")
    if failed:
        raise SystemExit(f"FAILED: error above {args.tolerance}")
    print("PASSED")


if __name__ == "__main__":
    main()
