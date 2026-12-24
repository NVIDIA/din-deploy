# SPDX-License-Identifier: Apache-2.0
"""Hide EEG channels, rebuild them with ONNX Runtime, and compare with the upstream ZUNA sampler."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import onnxruntime as ort
import torch
from export_zuna import load_model


def prepare(path, hide, start, seconds, meta):
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR").pick("eeg")
    if raw.info["sfreq"] != meta["sample_rate"]:
        raw.resample(meta["sample_rate"], verbose="ERROR")
    size = meta["samples_per_token"]
    times = int(seconds * meta["sample_rate"]) // size
    first = int(start * meta["sample_rate"])
    hidden = [raw.ch_names.index(name) for name in hide]
    repaired = sorted({*hidden, *(raw.ch_names.index(name) for name in raw.info["bads"])})
    truth = raw.get_data(units="uV")[:, first : first + times * size]
    if truth.shape[1] != times * size:
        raise ValueError("The recording is shorter than the requested window")
    # As in zuna.cpp: spline estimates replace the hidden channels, so their true signal never reaches the model.
    raw.info["bads"] = [raw.ch_names[index] for index in repaired]
    spline = raw.interpolate_bads(verbose="ERROR").get_data(units="uV")[:, first : first + times * size]
    reference = spline.mean(0)
    offset = (spline - reference).mean(1, keepdims=True)
    scale = ((spline - reference).std(1, keepdims=True) + 1) * meta["signal_scale"]
    masked = np.clip((spline - reference - offset) / scale, -1, 1).astype(np.float32)
    masked[repaired] = 0
    limit, bins = meta["position_limit_m"], meta["position_bins"]
    xyz = np.array([channel["loc"][:3] for channel in raw.info["chs"]])
    xyz = np.clip((xyz + limit) / (2 * limit) * bins, 0, bins - 1).astype(np.int64)
    # Token order: every channel for the first time step, then the next time step.
    tokens = masked.reshape(len(masked), times, size).transpose(1, 0, 2).reshape(1, -1, size)
    positions = np.concatenate(
        (np.tile(xyz, (times, 1)), np.repeat(np.arange(times), len(masked))[:, None]), axis=1, dtype=np.int64
    )

    def restore(values):
        values = values.reshape(times, len(masked), size).transpose(1, 0, 2).reshape(truth.shape)
        return values * scale + offset + reference

    # Score against the average of the good channels, which contains no hidden signal.
    common = np.delete(truth, repaired, axis=0).mean(0)
    return tokens, positions, hidden, truth - common, spline - common, lambda values: restore(values) - common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--eeg", type=Path, required=True, help="Recording readable by MNE, with channel positions")
    parser.add_argument("--hide", nargs="+", required=True, help="Good channels to hide and rebuild")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    meta = json.loads((args.model_dir / "metadata.json").read_text())
    tokens, positions, hidden, truth, spline, restore = prepare(args.eeg, args.hide, args.start, args.seconds, meta)
    steps = meta["diffusion_steps"]

    torch.manual_seed(0)
    noise = meta["noise_sigma"] * torch.randn(tokens.shape)
    encoder, decoder = (
        ort.InferenceSession(args.model_dir / f"{name}.onnx", providers=["CPUExecutionProvider"])
        for name in ("encoder", "decoder")
    )
    latent = encoder.run(None, {"tokens": tokens, "positions": positions})[0]
    sample = noise.numpy()
    for step in range(steps, 0, -1):
        inputs = {"sample": sample, "latent": latent, "positions": positions}
        sample = sample - decoder.run(None, inputs | {"timestep": np.array([step / steps], np.float32)})[0] / steps

    model, _ = load_model()
    torch.manual_seed(0)  # The upstream sampler draws the same noise from this seed.
    with torch.inference_mode():
        reference, _ = model.sample(
            encoder_input=torch.from_numpy(tokens),
            seq_lens=torch.tensor([tokens.shape[1]]),
            tok_idx=torch.from_numpy(positions)[None],
            sample_steps=steps,
        )
    reference = reference.numpy()
    error = np.abs(sample - reference).max() / np.abs(reference).max()
    print(f"Largest difference from upstream: {error:.2e} (tolerance {args.tolerance:.0e})")

    rebuilt = restore(sample)
    for name, index in zip(args.hide, hidden, strict=True):
        zuna, baseline = (np.corrcoef(signal[index], truth[index])[0, 1] for signal in (rebuilt, spline))
        print(f"{name}: correlation with the hidden signal {zuna:.3f} (spline interpolation {baseline:.3f})")
    # Written so that a NaN error also fails.
    if not error <= args.tolerance:
        raise SystemExit("FAILED")


if __name__ == "__main__":
    main()
