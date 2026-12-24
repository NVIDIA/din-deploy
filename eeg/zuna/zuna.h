// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace din::eeg::zuna
{
struct Config
{
    std::string provider = "trt-rtx";
    std::filesystem::path model_dir = "artifacts/zuna/onnx-bf16";
    std::filesystem::path ep_cache_dir = "artifacts/zuna/rt_cache";
    std::filesystem::path ep_context_dir = "artifacts/zuna/ep_context";
    float window_seconds = 5;
    int steps = 50;
    uint64_t seed = 0;
};

// CSV layout: channel names, three rows of x/y/z electrode positions in meters, then one row of microvolts per sample.
struct Recording
{
    std::vector<std::string> channels;
    std::vector<std::array<float, 3>> positions;
    std::vector<std::vector<float>> samples;  // samples[channel][time]
};

struct Timing
{
    float load_seconds = 0;
    float process_seconds = 0;
    int windows = 0;
};

Recording LoadRecording(const std::filesystem::path& path);
void SaveRecording(const std::filesystem::path& path, const Recording& recording);

// Rebuild the named channels from the others. Every other channel is left untouched.
Timing Repair(Recording& recording, const std::vector<std::string>& channels, const Config& config);
}  // namespace din::eeg::zuna
