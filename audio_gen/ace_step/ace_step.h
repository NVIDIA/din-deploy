// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace din::audio::ace_step
{
struct Config
{
    std::string provider = "trt-rtx";
    std::filesystem::path model_dir = "artifacts/ace-step/onnx-bf16";
    std::filesystem::path ep_cache_dir = "artifacts/ace-step/rt_cache";
    std::filesystem::path ep_context_dir = "artifacts/ace-step/ep_context";
};

struct Song
{
    std::string caption;
    std::string lyrics = "[Instrumental]";
    std::string language = "unknown";
    int bpm = 0;  // 0 lets the model choose, as do the empty strings below.
    std::string key;
    std::string time_signature;
    int seconds = 30;
    uint64_t seed = 0;
};

struct Result
{
    std::vector<float> samples;  // interleaved stereo
    int sample_rate = 0;
    float encode_seconds = 0;
    float diffusion_seconds = 0;
    float decode_seconds = 0;
};

Result Generate(const Song& song, const Config& config);
}  // namespace din::audio::ace_step
