# ACE-Step

[ACE-Step 1.5](https://huggingface.co/ACE-Music/Ace-Step1.5) generates 48 kHz stereo music from a style description and optional lyrics. This sample runs the Turbo model, which needs eight diffusion steps.

| Feature | Upstream toolkit | C++ sample |
| --- | :---: | :---: |
| Text to music, with or without lyrics | ✅ | ✅ |
| Tempo, key, time signature and duration | ✅ | ✅ |
| Language model that plans the song | ✅ | No |
| Covers, repainting and reference audio | ✅ | No |
| Batches | ✅ | No |
| CPU (FP32) / GPU (TensorRT RTX) | | ✅ |

## Export and validate

```bash
pip install -e ".[ace-step]"
python audio_gen/ace_step/model_export/export_ace_step.py --output artifacts/ace-step/onnx-bf16 --dtype bf16
python audio_gen/ace_step/model_export/export_ace_step.py --output artifacts/ace-step/onnx-fp32 --dtype fp32
python audio_gen/ace_step/model_export/validate_ace_step.py --model-dir artifacts/ace-step/onnx-fp32
```

Use FP32 on the CPU and BF16 on the GPU. There is no FP16 export because the prompt encoder produces NaNs in FP16. The export downloads about 6 GB and runs the modeling code that ships with the checkpoint, at a pinned revision.

Validation generates the same short song with ONNX Runtime on the CPU and with the released PyTorch sampler, then compares the latents and the audio.

## Run

```bash
cmake --build out/build/<preset> --config Release --target din_ace_step_cli
din_ace_step_cli "warm lo-fi hip hop, soft piano, vinyl crackle" --duration 30 --output song.wav
din_ace_step_cli "upbeat indie pop, female vocals" --lyrics lyrics.txt --language en --bpm 120 --key "C major" --time-signature 4
din_ace_step_cli "solo cello" --duration 10 --provider cpu --model-dir artifacts/ace-step/onnx-fp32
```

Lyrics are plain text with section tags such as `[Verse]` and `[Chorus]`. Songs can be 1 to 600 seconds long. On the GPU, each new duration builds a new transformer engine, while new prompts and seeds reuse it.

The three models load one after another, so peak memory is set by the transformer.

The sampler includes the wavelet correction ([DCW](https://arxiv.org/abs/2604.16044)) that upstream turns on by default for Turbo. The same seed gives a different song than upstream because the noise generators differ.

Model license: MIT. Model artifacts are downloaded separately.
