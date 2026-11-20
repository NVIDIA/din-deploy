// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace din::seedvr::detail
{
    struct ModelFiles
    {
        bool version_7b;
        std::filesystem::path dit;
        std::filesystem::path context;
    };

    inline ModelFiles ResolveModelFiles(const std::filesystem::path& directory,
                                        const std::string& precision, bool video)
    {
        namespace fs = std::filesystem;
        const fs::path named_7b = directory / ("seedvr2_7b_" + precision + "_dit.onnx");
        const fs::path context_7b = directory / "seedvr2_7b_fp16_positive_context.bin";
        const fs::path context_3b = directory / "seedvr2_3b_fp16_positive_context.bin";
        if (fs::is_regular_file(named_7b))
            return {true, named_7b, context_7b};
        if (!video)
            return {false, directory / ("seedvr2_3b_" + precision + "_dit.onnx"), context_3b};

        // Older video exports omit the variant from the DiT filename. Their
        // variant-specific context distinguishes 3B from 7B without relying on
        // the name of the model directory.
        const bool has_7b = fs::is_regular_file(context_7b);
        const bool has_3b = fs::is_regular_file(context_3b);
        if (has_7b && has_3b)
            throw std::invalid_argument("Ambiguous SeedVR video bundle: both 3B and 7B contexts exist. "
                "Use a separate model directory or a variant-specific 7B DiT filename.");
        const std::string filename = precision == "nvfp4"
                                         ? "seedvr2_video_nvfp4_dit.onnx"
                                         : precision == "fp8"
                                         ? "seedvr2_video_fp8_dit.onnx"
                                         : "seedvr2_video_dit.onnx";
        return {has_7b, directory / filename, has_7b ? context_7b : context_3b};
    }
} // namespace din::seedvr::detail
