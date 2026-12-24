# ZUNA

[`Zyphra/ZUNA1.1`](https://huggingface.co/Zyphra/ZUNA1.1) is a 380M-parameter diffusion model for scalp EEG. This sample uses it to rebuild bad electrodes from the good ones.

| Feature | Upstream toolkit | C++ sample |
| --- | :---: | :---: |
| Rebuild whole channels | ✅ | ✅ |
| Rebuild short bad segments | ✅ | No |
| Add new electrode positions | ✅ | No |
| CPU (FP32) / GPU (TensorRT RTX) | | ✅ |

## Export and validate

```bash
pip install -e ".[zuna]"
python eeg/zuna/model_export/export_zuna.py --output artifacts/zuna/onnx-bf16 --dtype bf16
python eeg/zuna/model_export/export_zuna.py --output artifacts/zuna/onnx-fp32 --dtype fp32
python eeg/zuna/model_export/validate_zuna.py --model-dir artifacts/zuna/onnx-fp32 --eeg recording.fif --hide C4
```

Use FP32 on the CPU and BF16 on the GPU. There is no FP16 export because one decoder layer reaches values near 6e5 and overflows.

Validation hides good channels, rebuilds them with ONNX Runtime on the CPU, and compares the result with the upstream PyTorch sampler. It also prints how well the rebuilt channel matches the hidden recording, next to spherical spline interpolation.

Validation was tested on the CPU with `TORCHDYNAMO_DISABLE=1`, which turns off `torch.compile` in the upstream model.

## Run

```bash
cmake --build out/build/<preset> --config Release --target din_zuna_cli
python eeg/zuna/model_export/convert_eeg.py recording.fif recording.csv
din_zuna_cli recording.csv --repair C4 F4 --output repaired.csv
din_zuna_cli recording.csv --repair C4 --provider cpu --model-dir artifacts/zuna/onnx-fp32
```

`convert_eeg.py` reads any format MNE supports and resamples to 256 Hz. The CSV has a row of channel names, three rows of x, y and z electrode positions in meters, and then one row of microvolts per sample. Only the channels passed to `--repair` change.

The recording is processed in 5 second windows. `--window` accepts up to 32 seconds, but attention memory grows with the square of channels times seconds.

ZUNA was trained on data referenced to the average of every electrode. A dead electrode has no usable signal to put in that average, so the sample fills it with a spline estimate first. Leaving it out can flip the rebuilt signal upside down.

ZUNA is for research use and is not validated for medical use. Model license: Apache-2.0. Model artifacts are downloaded separately.
