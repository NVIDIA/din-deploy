// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#define MINIAUDIO_IMPLEMENTATION
#include "audio.h"

#include <fstream>
#include <stdexcept>

#include <miniaudio.h>

namespace din::io
{
Audio LoadAudio(const std::filesystem::path& path, int target_rate)
{
    if (target_rate <= 0)
        throw std::invalid_argument("Audio sample rate must be positive");
    auto check = [](ma_result result)
    {
        if (result != MA_SUCCESS)
            throw std::runtime_error(std::string("Decode audio: ") + ma_result_description(result));
    };
    ma_decoder decoder;
    auto config = ma_decoder_config_init(ma_format_f32, 1, target_rate);
#ifdef _WIN32
    check(ma_decoder_init_file_w(path.c_str(), &config, &decoder));
#else
    check(ma_decoder_init_file(path.c_str(), &config, &decoder));
#endif
    struct Guard
    {
        ma_decoder* decoder;
        ~Guard()
        {
            ma_decoder_uninit(decoder);
        }
    } guard{&decoder};
    Audio audio;
    audio.sample_rate = target_rate;
    float block[16384];
    for (;;)
    {
        ma_uint64 count = 0;
        const auto status = ma_decoder_read_pcm_frames(&decoder, block, 16384, &count);
        if (status != MA_SUCCESS && status != MA_AT_END)
            check(status);
        audio.samples.insert(audio.samples.end(), block, block + count);
        if (status == MA_AT_END || count == 0)
            break;
    }
    if (audio.samples.empty())
        throw std::runtime_error("The audio file contains no samples");
    return audio;
}

void SaveWav(const std::filesystem::path& path, const std::vector<float>& samples, int channels, int sample_rate)
{
    // miniaudio's own file writer drops errors from the final flush, so write through a stream and check that.
    std::ofstream file(path, std::ios::binary);
    const auto write = [](ma_encoder* encoder, const void* data, size_t size, size_t* written) -> ma_result
    {
        auto& stream = *static_cast<std::ofstream*>(encoder->pUserData);
        stream.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        *written = stream ? size : 0;
        return stream ? MA_SUCCESS : MA_IO_ERROR;
    };
    const auto seek = [](ma_encoder* encoder, ma_int64 offset, ma_seek_origin origin) -> ma_result
    {
        auto& stream = *static_cast<std::ofstream*>(encoder->pUserData);
        stream.seekp(offset, origin == ma_seek_origin_start ? std::ios::beg : std::ios::cur);
        return stream ? MA_SUCCESS : MA_IO_ERROR;
    };
    ma_encoder encoder;
    const auto config = ma_encoder_config_init(ma_encoding_format_wav, ma_format_f32, channels, sample_rate);
    auto status = ma_encoder_init(write, seek, &file, &config, &encoder);
    if (status == MA_SUCCESS)
    {
        const ma_uint64 frames = samples.size() / channels;
        ma_uint64 written = 0;
        status = ma_encoder_write_pcm_frames(&encoder, samples.data(), frames, &written);
        ma_encoder_uninit(&encoder);
        if (status == MA_SUCCESS && written != frames)
            status = MA_IO_ERROR;
    }
    file.close();
    if (status != MA_SUCCESS || !file)
        throw std::runtime_error("Cannot write " + path.string());
}
}  // namespace din::io
