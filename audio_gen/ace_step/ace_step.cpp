// SPDX-License-Identifier: Apache-2.0
#include "ace_step.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>

#include "nvtx_helper.h"
#include "ort_session.h"
#include "rng.h"
#include "tokenizer.h"
#include <nlohmann/json.hpp>

namespace
{
using din::common::OrtRunner;
using din::common::TensorBuffer;
using namespace din::audio::ace_step;

constexpr size_t kAudioChannels = 2;
// The audio decoder runs on fixed-size chunks. One latent frame reaches at most 10 frames to either side, so
// dropping 16 frames at every inner chunk edge gives the same audio as decoding the whole song at once.
constexpr size_t kChunkFrames = 256;
constexpr size_t kChunkMargin = 16;

float Seconds(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
}

std::string OrUnset(const std::string& value)
{
    return value.empty() ? "N/A" : value;
}

std::string TextPrompt(const Song& song)
{
    return "# Instruction\nFill the audio semantic mask based on the given conditions:\n\n# Caption\n" + song.caption +
           "\n\n# Metas\n- bpm: " + (song.bpm > 0 ? std::to_string(song.bpm) : "N/A") +
           "\n- timesignature: " + OrUnset(song.time_signature) + "\n- keyscale: " + OrUnset(song.key) +
           "\n- duration: " + std::to_string(song.seconds) + " seconds\n<|endoftext|>\n";
}

std::string LyricPrompt(const Song& song)
{
    return "# Languages\n" + song.language + "\n\n# Lyric\n" + song.lyrics + "<|endoftext|>";
}

// One Euler step followed by ACE-Step's wavelet correction. The correction moves the new sample away from the
// predicted clean one, and that difference is velocity * next. A Haar pair splits it into a mean and a difference.
void Step(float* sample, const float* velocity, size_t frames, size_t channels, float current, float next,
          float low_scale, float high_scale)
{
    const float low = current * low_scale * next / 2;
    const float high = (1 - current) * high_scale * next / 2;
    for (size_t frame = 0; frame < frames; frame += 2)
        for (size_t channel = 0; channel < channels; ++channel)
        {
            const size_t first = frame * channels + channel, second = first + channels;
            const float mean = low * (velocity[first] + velocity[second]);
            const float difference = high * (velocity[first] - velocity[second]);
            sample[first] += mean + difference - velocity[first] * (current - next);
            sample[second] += mean - difference - velocity[second] * (current - next);
        }
}
}  // namespace

namespace din::audio::ace_step
{
Result Generate(const Song& song, const Config& config)
{
    std::ifstream file(config.model_dir / "metadata.json");
    if (!file)
        throw std::runtime_error("Cannot read " + (config.model_dir / "metadata.json").string());
    const auto metadata = nlohmann::json::parse(file);
    // The export ID keeps contexts compiled from another export from being reused.
    const auto cache_key = metadata.at("dtype").get<std::string>() + "_" + metadata.at("export_id").get<std::string>();
    const auto channels = metadata.at("latent_channels").get<size_t>();
    const auto frame_samples = metadata.at("samples_per_frame").get<size_t>();
    const auto max_frames = metadata.at("max_frames").get<size_t>();
    const auto max_text = metadata.at("max_text_tokens").get<size_t>();
    const auto max_lyrics = metadata.at("max_lyric_tokens").get<size_t>();
    Result result;
    result.sample_rate = metadata.at("sample_rate").get<int>();

    const size_t frames_per_second = result.sample_rate / frame_samples;
    if (song.seconds < 1 || song.seconds > static_cast<int>(max_frames / frames_per_second))
        throw std::invalid_argument("The duration must be 1 to " + std::to_string(max_frames / frames_per_second) +
                                    " seconds");
    // The transformer needs an even number of frames.
    const size_t frames = (song.seconds * frames_per_second + 1) / 2 * 2;

    const io::Tokenizer tokenizer((config.model_dir / "tokenizer.json").string(), io::TokenizerFormat::ByteBpeJson);
    auto text_ids = tokenizer.Encode(TextPrompt(song));
    auto lyric_ids = tokenizer.Encode(LyricPrompt(song));
    // The Hugging Face tokenizer closes every sequence with this token; din::io::Tokenizer leaves it out.
    text_ids.push_back(tokenizer.TokenId("<|endoftext|>"));
    lyric_ids.push_back(tokenizer.TokenId("<|endoftext|>"));
    if (text_ids.size() > max_text || lyric_ids.size() > max_lyrics)
        throw std::invalid_argument("The prompt or the lyrics are too long: " + std::to_string(text_ids.size()) + "/" +
                                    std::to_string(max_text) + " and " + std::to_string(lyric_ids.size()) + "/" +
                                    std::to_string(max_lyrics) + " tokens");

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ace_step"};
    if (config.provider == "trt-rtx")
        common::RegisterTensorRTRTXProvider(env);
    const common::EpContextOptions context{config.ep_context_dir.string()};
    const auto make_runner = [&](const std::string& name, const common::ModelProfile& profile)
    {
        return std::make_unique<OrtRunner>(env, (config.model_dir / (name + ".onnx")).string(), config.provider,
                                           config.ep_cache_dir.string(), context, profile);
    };
    const auto run_options = [](const OrtRunner& runner)
    {
        Ort::RunOptions options;
        if (runner.HasDeviceIo())
            options.AddConfigEntry("disable_synchronize_execution_providers", "1");
        return options;
    };

    // Each model is released before the next one loads, so peak memory is that of the transformer alone.
    std::vector<float> condition;
    std::vector<int64_t> condition_shape;
    {
        common::nvtx_scoped_range range{"ace_step.encode"};
        const auto start = std::chrono::steady_clock::now();
        common::ModelProfile profile;
        profile.min_shapes = "text_ids:1x2,lyric_ids:1x2";
        profile.opt_shapes = "text_ids:1x64,lyric_ids:1x256";
        profile.max_shapes = "text_ids:1x" + std::to_string(max_text) + ",lyric_ids:1x" + std::to_string(max_lyrics);
        profile.cache_subpath = "ace_step_condition_encoder_" + cache_key;
        const auto runner = make_runner("condition_encoder", profile);
        const bool device = runner->HasDeviceIo();
        TensorBuffer<int64_t> text(*runner, {1, static_cast<int64_t>(text_ids.size())}, device);
        TensorBuffer<int64_t> lyrics(*runner, {1, static_cast<int64_t>(lyric_ids.size())}, device);
        std::ranges::copy(text_ids, text.HostData());
        std::ranges::copy(lyric_ids, lyrics.HostData());
        const auto width = metadata.at("condition_channels").get<size_t>();
        const size_t tokens = lyric_ids.size() + 1 + text_ids.size();
        condition_shape = {1, static_cast<int64_t>(tokens), static_cast<int64_t>(width)};
        TensorBuffer<float> output(*runner, condition_shape, device);
        Ort::IoBinding binding(runner->session);
        binding.BindInput("text_ids", text.BindingValue());
        binding.BindInput("lyric_ids", lyrics.BindingValue());
        binding.BindOutput("condition", output.BindingValue());
        text.CopyAsyncToDevice();
        lyrics.CopyAsyncToDevice();
        runner->session.Run(run_options(*runner), binding);
        output.CopyAsyncToHostWithNotification().Sync();
        condition.assign(output.HostData(), output.HostData() + tokens * width);
        result.encode_seconds = Seconds(start);
    }

    std::vector<float> latents(frames * channels);
    {
        common::nvtx_scoped_range range{"ace_step.diffusion"};
        const auto start = std::chrono::steady_clock::now();
        const auto width = std::to_string(condition_shape[2]);
        const auto sample_shape = "sample:1x" + std::to_string(frames) + "x" + std::to_string(channels);
        const auto shapes = [&](size_t tokens)
        {
            return sample_shape + ",timestep:1,condition:1x" + std::to_string(tokens) + "x" + width;
        };
        common::ModelProfile profile;
        // The duration is fixed per engine; the prompt length is not, so new prompts reuse the engine.
        profile.min_shapes = shapes(2);
        profile.opt_shapes = shapes(320);
        profile.max_shapes = shapes(max_text + 1 + max_lyrics);
        profile.cache_subpath = "ace_step_transformer_" + std::to_string(frames) + "_" + cache_key;
        const auto runner = make_runner("transformer", profile);
        const bool device = runner->HasDeviceIo();
        const std::vector<int64_t> shape{1, static_cast<int64_t>(frames), static_cast<int64_t>(channels)};
        TensorBuffer<float> sample(*runner, shape, device), velocity(*runner, shape, device);
        TensorBuffer<float> timestep(*runner, {1}, device), prompt(*runner, condition_shape, device);
        Ort::IoBinding binding(runner->session);
        binding.BindInput("sample", sample.BindingValue());
        binding.BindInput("timestep", timestep.BindingValue());
        binding.BindInput("condition", prompt.BindingValue());
        binding.BindOutput("velocity", velocity.BindingValue());
        std::ranges::copy(condition, prompt.HostData());
        prompt.CopyAsyncToDevice();
        common::GenerateNormalCpu({sample.HostData(), latents.size()}, song.seed, common::Rng::CpuPhilox);

        const auto options = run_options(*runner);
        const auto timesteps = metadata.at("timesteps").get<std::vector<float>>();
        for (size_t step = 0; step < timesteps.size(); ++step)
        {
            *timestep.HostData() = timesteps[step];
            sample.CopyAsyncToDevice();
            timestep.CopyAsyncToDevice();
            runner->session.Run(options, binding);
            velocity.CopyAsyncToHostWithNotification().Sync();
            Step(sample.HostData(), velocity.HostData(), frames, channels, timesteps[step],
                 step + 1 < timesteps.size() ? timesteps[step + 1] : 0, metadata.at("wavelet_low_scale").get<float>(),
                 metadata.at("wavelet_high_scale").get<float>());
        }
        std::copy_n(sample.HostData(), latents.size(), latents.begin());
        result.diffusion_seconds = Seconds(start);
    }

    common::nvtx_scoped_range range{"ace_step.decode"};
    const auto start = std::chrono::steady_clock::now();
    const size_t chunk = std::min(frames, kChunkFrames), chunk_samples = chunk * frame_samples;
    common::ModelProfile profile;
    profile.min_shapes = profile.opt_shapes = profile.max_shapes =
        "latent:1x" + std::to_string(chunk) + "x" + std::to_string(channels);
    profile.cache_subpath = "ace_step_audio_decoder_" + std::to_string(chunk) + "_" + cache_key;
    const auto runner = make_runner("audio_decoder", profile);
    const bool device = runner->HasDeviceIo();
    TensorBuffer<float> latent(*runner, {1, static_cast<int64_t>(chunk), static_cast<int64_t>(channels)}, device);
    TensorBuffer<float> audio(*runner, {1, kAudioChannels, static_cast<int64_t>(chunk_samples)}, device);
    Ort::IoBinding binding(runner->session);
    binding.BindInput("latent", latent.BindingValue());
    binding.BindOutput("audio", audio.BindingValue());
    const auto options = run_options(*runner);
    result.samples.resize(frames * frame_samples * kAudioChannels);
    for (size_t written = 0; written < frames;)
    {
        // The last chunk ends at the last frame, which keeps the shape fixed.
        const size_t begin = std::min(written > 0 ? written - kChunkMargin : 0, frames - chunk);
        const size_t end = begin + chunk == frames ? frames : begin + chunk - kChunkMargin;
        std::copy_n(latents.begin() + static_cast<std::ptrdiff_t>(begin * channels), chunk * channels,
                    latent.HostData());
        latent.CopyAsyncToDevice();
        runner->session.Run(options, binding);
        audio.CopyAsyncToHostWithNotification().Sync();
        for (size_t channel = 0; channel < kAudioChannels; ++channel)
            for (size_t index = written * frame_samples; index < end * frame_samples; ++index)
                result.samples[index * kAudioChannels + channel] =
                    audio.HostData()[channel * chunk_samples + index - begin * frame_samples];
        written = end;
    }

    // Drop the frame that only makes the transformer length even.
    result.samples.resize(static_cast<size_t>(song.seconds) * result.sample_rate * kAudioChannels);

    // Upstream normalizes the peak to -1 dB.
    float peak = 0;
    for (const float value : result.samples)
        peak = std::max(peak, std::abs(value));
    if (peak >= 1e-6F)
        for (float& value : result.samples)
            value *= std::pow(10.0F, -1.0F / 20) / peak;
    result.decode_seconds = Seconds(start);
    return result;
}
}  // namespace din::audio::ace_step
