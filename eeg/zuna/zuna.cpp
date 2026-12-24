// SPDX-License-Identifier: Apache-2.0
#include "zuna.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <memory>
#include <numbers>
#include <sstream>
#include <stdexcept>

#include "nvtx_helper.h"
#include "ort_session.h"
#include "rng.h"
#include <nlohmann/json.hpp>

namespace din::eeg::zuna
{
using din::common::OrtRunner;
using din::common::TensorBuffer;

namespace
{
std::vector<std::string> SplitRow(std::string line)
{
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    std::vector<std::string> cells;
    std::stringstream stream(line);
    for (std::string cell; std::getline(stream, cell, ',');)
        cells.push_back(cell);
    return cells;
}

float Seconds(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<float>(std::chrono::steady_clock::now() - start).count();
}

// Solve a small dense system in place with partial pivoting.
std::vector<double> Solve(std::vector<std::vector<double>> matrix, std::vector<double> rhs)
{
    const size_t size = rhs.size();
    for (size_t column = 0; column < size; ++column)
    {
        size_t pivot = column;
        for (size_t row = column + 1; row < size; ++row)
            if (std::abs(matrix[row][column]) > std::abs(matrix[pivot][column]))
                pivot = row;
        if (std::abs(matrix[pivot][column]) < 1e-14)
            throw std::invalid_argument("Electrode positions do not define a head shape");
        std::swap(matrix[pivot], matrix[column]);
        std::swap(rhs[pivot], rhs[column]);
        for (size_t row = column + 1; row < size; ++row)
        {
            const double factor = matrix[row][column] / matrix[column][column];
            for (size_t k = column; k < size; ++k)
                matrix[row][k] -= factor * matrix[column][k];
            rhs[row] -= factor * rhs[column];
        }
    }
    for (size_t row = size; row-- > 0;)
    {
        for (size_t k = row + 1; k < size; ++k)
            rhs[row] -= matrix[row][k] * rhs[k];
        rhs[row] /= matrix[row][row];
    }
    return rhs;
}

// Spherical spline weights (Perrin et al. 1989, order 4) that estimate each bad channel from the good ones.
std::vector<std::vector<double>> SplineWeights(const std::vector<std::array<float, 3>>& positions,
                                               const std::vector<size_t>& good, const std::vector<size_t>& bad)
{
    // Fit a sphere: |p|^2 = 2 p.c + (r^2 - |c|^2), in decimeters for conditioning.
    std::vector<std::vector<double>> normal(4, std::vector<double>(4, 0));
    std::vector<double> rhs(4, 0);
    for (const auto& p : positions)
    {
        const double row[4] = {p[0] * 10, p[1] * 10, p[2] * 10, 1};
        const double squared = row[0] * row[0] + row[1] * row[1] + row[2] * row[2];
        for (size_t i = 0; i < 4; ++i)
        {
            rhs[i] += row[i] * squared;
            for (size_t j = 0; j < 4; ++j)
                normal[i][j] += row[i] * row[j];
        }
    }
    const auto sphere = Solve(normal, rhs);
    std::vector<std::array<double, 3>> unit;
    for (const auto& p : positions)
    {
        std::array<double, 3> v{p[0] * 10 - sphere[0] / 2, p[1] * 10 - sphere[1] / 2, p[2] * 10 - sphere[2] / 2};
        const double norm = std::hypot(v[0], v[1], v[2]);
        unit.push_back({v[0] / norm, v[1] / norm, v[2] / norm});
    }
    const auto kernel = [&](size_t a, size_t b)
    {
        const double x =
            std::clamp(unit[a][0] * unit[b][0] + unit[a][1] * unit[b][1] + unit[a][2] * unit[b][2], -1.0, 1.0);
        double sum = 0, previous = 1, current = x;
        for (int n = 1; n <= 50; ++n)
        {
            sum += (2 * n + 1) / std::pow(n * (n + 1.0), 4) * current;
            const double next = ((2 * n + 1) * x * current - n * previous) / (n + 1);
            previous = current;
            current = next;
        }
        return sum / (4 * std::numbers::pi);
    };
    const size_t size = good.size();
    std::vector<std::vector<double>> system(size + 1, std::vector<double>(size + 1, 1));
    system[size][size] = 0;
    for (size_t i = 0; i < size; ++i)
        for (size_t j = 0; j < size; ++j)
            system[i][j] = kernel(good[i], good[j]) + (i == j ? 1e-5 : 0);
    std::vector<std::vector<double>> weights;
    for (const size_t target : bad)
    {
        std::vector<double> right(size + 1, 1);
        for (size_t i = 0; i < size; ++i)
            right[i] = kernel(target, good[i]);
        // The system is symmetric, so solving it against the kernel row gives the weights directly.
        weights.push_back(Solve(system, right));
    }
    return weights;
}
}  // namespace

Recording LoadRecording(const std::filesystem::path& path)
{
    std::ifstream file(path);
    std::string line;
    if (!std::getline(file, line))
        throw std::runtime_error("Cannot read EEG recording: " + path.string());
    Recording recording;
    recording.channels = SplitRow(line);
    const size_t count = recording.channels.size();
    recording.positions.resize(count);
    recording.samples.resize(count);
    for (size_t row = 0; std::getline(file, line); ++row)
    {
        const auto cells = SplitRow(line);
        if (cells.size() != count)
            throw std::runtime_error("EEG row " + std::to_string(row + 2) + " has the wrong number of columns");
        for (size_t channel = 0; channel < count; ++channel)
        {
            const auto& cell = cells[channel];
            const char* const cell_end = cell.data() + cell.size();
            float value = 0;
            const auto [end, error] = std::from_chars(cell.data(), cell_end, value);
            if (error != std::errc{} || end != cell_end || !std::isfinite(value))
                throw std::runtime_error("EEG row " + std::to_string(row + 2) + ", channel " +
                                         recording.channels[channel] + " is not a finite number");
            if (row < 3)
                recording.positions[channel][row] = value;
            else
                recording.samples[channel].push_back(value);
        }
    }
    return recording;
}

void SaveRecording(const std::filesystem::path& path, const Recording& recording)
{
    // Replace the destination only after a complete write; it may be the input recording.
    auto partial = path;
    partial += ".partial";
    std::ofstream file(partial);
    file.precision(9);
    const auto write_row = [&](auto value)
    {
        for (size_t channel = 0; channel < recording.channels.size(); ++channel)
            file << (channel ? "," : "") << value(channel);
        file << '\n';
    };
    write_row(
        [&](size_t channel)
        {
            return recording.channels[channel];
        });
    for (size_t axis = 0; axis < 3; ++axis)
        write_row(
            [&](size_t channel)
            {
                return recording.positions[channel][axis];
            });
    for (size_t time = 0; time < recording.samples.front().size(); ++time)
        write_row(
            [&](size_t channel)
            {
                return recording.samples[channel][time];
            });
    file.close();
    if (!file)
        throw std::runtime_error("Cannot write EEG recording: " + partial.string());
    std::filesystem::rename(partial, path);
}

Timing Repair(Recording& recording, const std::vector<std::string>& channels, const Config& config)
{
    din::common::nvtx_scoped_range range{"zuna.repair"};
    const auto load_start = std::chrono::steady_clock::now();
    std::ifstream file(config.model_dir / "metadata.json");
    if (!file)
        throw std::runtime_error("Cannot read ZUNA metadata");
    const auto metadata = nlohmann::json::parse(file);
    const auto dtype = metadata.at("dtype").get<std::string>();
    const auto export_id = metadata.at("export_id").get<std::string>();
    if (config.provider == "cpu" && dtype != "fp32")
        throw std::runtime_error("Use an FP32 ZUNA export with the CPU provider");
    if (config.steps < 1)
        throw std::invalid_argument("ZUNA needs at least one diffusion step");

    const size_t channel_count = recording.channels.size();
    std::vector<bool> repaired(channel_count, false);
    for (const auto& name : channels)
    {
        const auto found = std::find(recording.channels.begin(), recording.channels.end(), name);
        if (found == recording.channels.end())
            throw std::invalid_argument("Unknown EEG channel: " + name);
        repaired[found - recording.channels.begin()] = true;
    }
    std::vector<size_t> good, bad;
    for (size_t channel = 0; channel < channel_count; ++channel)
        (repaired[channel] ? bad : good).push_back(channel);
    if (bad.empty() || good.size() < 4)
        throw std::invalid_argument("Name at least one channel to repair and leave at least four good channels");
    const auto weights = SplineWeights(recording.positions, good, bad);

    const auto token_size = metadata.at("samples_per_token").get<size_t>();
    const auto samples_per_second = metadata.at("sample_rate").get<float>();
    const size_t length = recording.samples.front().size();
    const size_t requested =
        config.window_seconds > 0 ? static_cast<size_t>(config.window_seconds * samples_per_second) / token_size : 0;
    const size_t times = std::min(requested, length / token_size);
    if (times == 0 || times > metadata.at("max_time_tokens").get<size_t>())
        throw std::invalid_argument("The window must hold 0.125 to 32 seconds of EEG");
    const size_t window = times * token_size;
    const size_t tokens = times * channel_count;
    const auto max_tokens = metadata.at("max_tokens").get<size_t>();
    if (tokens > max_tokens)
        throw std::invalid_argument("The window has " + std::to_string(tokens) + " tokens, but ZUNA supports " +
                                    std::to_string(max_tokens) + "; use a shorter --window");

    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "zuna"};
    if (config.provider == "trt-rtx")
        din::common::RegisterTensorRTRTXProvider(env);
    const din::common::EpContextOptions context{config.ep_context_dir.string()};
    const auto count = std::to_string(tokens);
    const auto width = std::to_string(token_size);
    const auto make_runner = [&](const std::string& name, const std::string& shapes, Ort::SyncStream* stream)
    {
        din::common::ModelProfile profile;
        // The window is fixed for the whole recording, so each engine is built for one shape.
        profile.min_shapes = profile.opt_shapes = profile.max_shapes = shapes;
        // The export ID keeps contexts compiled from another export from being reused.
        profile.cache_subpath = "zuna_" + name + "_" + dtype + "_" + count + "_" + export_id;
        return std::make_unique<OrtRunner>(env, (config.model_dir / (name + ".onnx")).string(), config.provider,
                                           config.ep_cache_dir.string(), context, profile, stream);
    };
    const auto values_shape = "1x" + count + "x" + width;
    const auto encoder = make_runner("encoder", "tokens:" + values_shape + ",positions:" + count + "x4", nullptr);
    const auto decoder = make_runner(
        "decoder", "sample:" + values_shape + ",latent:" + values_shape + ",positions:" + count + "x4,timestep:1",
        encoder->compute_stream);

    const bool device = encoder->HasDeviceIo();
    const std::vector<int64_t> shape{1, static_cast<int64_t>(tokens), static_cast<int64_t>(token_size)};
    TensorBuffer<float> input(*encoder, shape, device), latent(*encoder, shape, device);
    TensorBuffer<float> sample(*decoder, shape, device), velocity(*decoder, shape, device);
    TensorBuffer<float> timestep(*decoder, {1}, device);
    TensorBuffer<int64_t> positions(*encoder, {static_cast<int64_t>(tokens), 4}, device);
    Ort::IoBinding encoder_binding(encoder->session), decoder_binding(decoder->session);
    encoder_binding.BindInput("tokens", input.BindingValue());
    encoder_binding.BindInput("positions", positions.BindingValue());
    encoder_binding.BindOutput("latent", latent.BindingValue());
    decoder_binding.BindInput("sample", sample.BindingValue());
    decoder_binding.BindInput("latent", latent.BindingValue());
    decoder_binding.BindInput("positions", positions.BindingValue());
    decoder_binding.BindInput("timestep", timestep.BindingValue());
    decoder_binding.BindOutput("velocity", velocity.BindingValue());
    Ort::RunOptions options;
    if (device)
        options.AddConfigEntry("disable_synchronize_execution_providers", "1");

    // Token order: every channel for the first time step, then the next time step.
    const auto limit = metadata.at("position_limit_m").get<float>();
    const auto bins = metadata.at("position_bins").get<int64_t>();
    for (size_t token = 0; token < tokens; ++token)
    {
        int64_t* row = positions.HostData() + token * 4;
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const float scaled = (recording.positions[token % channel_count][axis] + limit) / (2 * limit);
            row[axis] = std::clamp(static_cast<int64_t>(scaled * static_cast<float>(bins)), int64_t{0}, bins - 1);
        }
        row[3] = static_cast<int64_t>(token / channel_count);
    }
    positions.CopyAsyncToDevice();

    Timing timing;
    timing.load_seconds = Seconds(load_start);
    const auto process_start = std::chrono::steady_clock::now();
    const auto signal_scale = metadata.at("signal_scale").get<float>();
    const auto noise_sigma = metadata.at("noise_sigma").get<float>();
    const size_t value_count = tokens * token_size;
    const auto value_index = [&](size_t channel, size_t time)
    {
        return (time / token_size * channel_count + channel) * token_size + time % token_size;
    };
    // ZUNA expects the average reference to cover every channel. A bad channel's own signal is unusable, so a spline
    // estimate stands in for it there and sets the amplitude of the rebuilt signal.
    auto filled = recording.samples;
    for (size_t index = 0; index < bad.size(); ++index)
        for (size_t time = 0; time < length; ++time)
        {
            double value = 0;
            for (size_t k = 0; k < good.size(); ++k)
                value += weights[index][k] * recording.samples[good[k]][time];
            filled[bad[index]][time] = static_cast<float>(value);
        }
    for (size_t written = 0; written < length; ++timing.windows)
    {
        din::common::nvtx_scoped_range window_range{"zuna.window"};
        // The last window ends at the last sample and overlaps the previous one, which keeps the shape fixed.
        const size_t begin = std::min(written, length - window);
        std::vector<double> reference(window, 0), means(channel_count), deviations(channel_count);
        for (const auto& channel : filled)
            for (size_t time = 0; time < window; ++time)
                reference[time] += channel[begin + time] / static_cast<double>(channel_count);

        input.Fill(0);
        for (size_t channel = 0; channel < channel_count; ++channel)
        {
            double sum = 0, squares = 0;
            for (size_t time = 0; time < window; ++time)
            {
                const double value = filled[channel][begin + time] - reference[time];
                sum += value;
                squares += value * value;
            }
            means[channel] = sum / static_cast<double>(window);
            // Upstream adds 1e-6 V, which is 1 microvolt.
            deviations[channel] =
                std::sqrt(std::max(0.0, squares / static_cast<double>(window) - means[channel] * means[channel])) + 1;
            for (size_t time = 0; !repaired[channel] && time < window; ++time)
            {
                const double value = (filled[channel][begin + time] - reference[time] - means[channel]) /
                                     (deviations[channel] * signal_scale);
                input.HostData()[value_index(channel, time)] = static_cast<float>(std::clamp(value, -1.0, 1.0));
            }
        }

        input.CopyAsyncToDevice();
        encoder->session.Run(options, encoder_binding);
        din::common::GenerateNormalCpu({sample.HostData(), value_count}, config.seed + timing.windows,
                                       din::common::Rng::CpuPhilox);
        for (size_t index = 0; index < value_count; ++index)
            sample.HostData()[index] *= noise_sigma;
        for (int step = config.steps; step > 0; --step)
        {
            *timestep.HostData() = static_cast<float>(step) / static_cast<float>(config.steps);
            sample.CopyAsyncToDevice();
            timestep.CopyAsyncToDevice();
            decoder->session.Run(options, decoder_binding);
            velocity.CopyAsyncToHostWithNotification().Sync();
            for (size_t index = 0; index < value_count; ++index)
                sample.HostData()[index] -= velocity.HostData()[index] / static_cast<float>(config.steps);
        }

        for (const size_t channel : bad)
            for (size_t time = written - begin; time < window; ++time)
                recording.samples[channel][begin + time] = static_cast<float>(
                    sample.HostData()[value_index(channel, time)] * signal_scale * deviations[channel] +
                    means[channel] + reference[time]);
        written = begin + window;
    }
    timing.process_seconds = Seconds(process_start);
    return timing;
}
}  // namespace din::eeg::zuna
