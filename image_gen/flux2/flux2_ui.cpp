// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <thread>

#include "flux2.h"
#include "flux2_cli.h"
#include "io/image.h"
#include "utils.h"
#include <argparse/argparse.hpp>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

namespace
{
// Stable per-root namespace prevents a different model directory from reusing stale engines.
std::string CacheNamespace(const std::filesystem::path& root)
{
    const auto path = std::filesystem::weakly_canonical(root).generic_u8string();
    uint64_t hash = 14695981039346656037ull;
    for (const auto c : path)
    {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ull;
    }
    return "root_" + std::to_string(hash);
}

struct Request
{
    Flux2Config config;
    Flux2GenerationOptions generation;
    bool random_seeds = false;
};

struct Result
{
    Flux2Image image;
    unsigned int seed = 0;
    GLuint texture = 0;
};

// Only the worker touches the pipeline; all graphics resources belong to the UI thread.
class Generator
{
public:
    Generator()
        : worker_(
              [this]
              {
                  Run();
              })
    {
    }

    ~Generator()
    {
        {
            std::lock_guard lock(mutex);
            closing_ = true;
        }
        cv_.notify_one();
        worker_.join();
    }

    void Submit(Request request)
    {
        std::lock_guard lock(mutex);
        if (busy)
            return;
        busy = true;
        failed = false;
        status = "Loading models (first compilation can take several minutes)";
        completed = 0;
        total = request.config.steps * static_cast<int>(request.config.num_images);
        request_ = std::move(request);
        cv_.notify_one();
    }

    std::mutex mutex;
    bool busy = false, failed = false;
    std::string status = "Ready";
    int completed = 0, total = 1;
    size_t used_mb = 0, total_mb = 0;
    std::vector<Result> ready;

private:
    static bool SameBackend(const Flux2Config& a, const Flux2Config& b)
    {
        return a.processing == b.processing && a.provider == b.provider &&
            a.width == b.width && a.height == b.height;
    }

    void UpdateMemory()
    {
        size_t free = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free, &total_bytes) == cudaSuccess)
        {
            std::lock_guard lock(mutex);
            used_mb = (total_bytes - free) / (1024 * 1024);
            total_mb = total_bytes / (1024 * 1024);
        }
        else
            cudaGetLastError();
    }

    void Run()
    {
        std::unique_ptr<Flux2ProcessingPipeline> pipeline;
        std::optional<Flux2Config> loaded;
        std::mt19937 random(std::random_device{}());
        for (;;)
        {
            std::unique_lock lock(mutex);
            cv_.wait_for(lock, std::chrono::milliseconds(500),
                         [&]
                         {
                             return closing_ || request_.has_value();
                         });
            if (closing_)
                break;
            if (!request_)
            {
                lock.unlock();
                if (loaded && loaded->provider == Flux2ExecutionProvider::TrtRtx)
                    UpdateMemory();
                continue;
            }
            Request request = std::move(*request_);
            request_.reset();
            lock.unlock();
            try
            {
                const auto& config = request.config;
                ValidateFlux2Config(config);
                if (!loaded || !SameBackend(*loaded, config))
                {
                    pipeline.reset();  // Release old engines before allocating the replacement.
                    loaded.reset();
                    pipeline = CreateFlux2Pipeline(config);
                    loaded = config;
                    pipeline->Initialize();
                }
                pipeline->UpdateModels(config);
                loaded = config;
                pipeline->SetPrompt(config.prompt);
                for (unsigned int i = 0; i < config.num_images; ++i)
                {
                    const unsigned int seed = request.random_seeds ? random() : config.seed + i;
                    auto image = pipeline->GenerateImage(
                        seed,
                        [&](const char* stage, int step, int)
                        {
                            {
                                std::lock_guard guard(mutex);
                                completed = static_cast<int>(i) * config.steps + step;
                                status = "Image " + std::to_string(i + 1) + "/" + std::to_string(config.num_images) +
                                         ": " + stage;
                            }
                            if (config.provider == Flux2ExecutionProvider::TrtRtx)
                                UpdateMemory();
                        },
                        request.generation);
                    if (!config.output_path.empty())
                    {
                        std::filesystem::create_directories(config.output_path);
                        const auto file =
                            config.output_path / ("flux2_" + std::to_string(i) + "_" + std::to_string(seed) + ".png");
                        if (!din::io::SaveRgbFloatImage(file.string(), image.data.data(), image.height, image.width,
                                                        din::io::ImageValueRange::MinusOneToOne))
                            throw std::runtime_error("Could not save " + file.string());
                    }
                    std::lock_guard guard(mutex);
                    ready.push_back({std::move(image), seed, 0});
                }
                std::lock_guard guard(mutex);
                completed = total;
                status = "Done";
            }
            catch (const Flux2StageLoadError& error)
            {
                std::lock_guard guard(mutex);
                status = std::string("Error: ") + error.what();
                failed = true;
            }
            catch (const std::exception& error)
            {
                pipeline.reset();
                loaded.reset();
                std::lock_guard guard(mutex);
                status = std::string("Error: ") + error.what();
                failed = true;
            }
            std::lock_guard guard(mutex);
            busy = false;
        }
        // Destroy sessions, streams and GPU allocations on their owning thread.
    }

    std::condition_variable cv_;
    bool closing_ = false;
    std::optional<Request> request_;
    std::thread worker_;
};

void Upload(Result& result)
{
    const auto& img = result.image;
    const size_t pixels = static_cast<size_t>(img.width) * img.height;
    if (!pixels || img.data.size() != pixels * 3)
        throw std::runtime_error("Invalid image returned by pipeline");
    std::vector<unsigned char> rgb(pixels * 3);
    for (size_t p = 0; p < pixels; ++p)
        for (size_t c = 0; c < 3; ++c)
        {
            const float v = img.data[c * pixels + p];
            rgb[p * 3 + c] =
                std::isfinite(v)
                    ? static_cast<unsigned char>(std::lround(std::clamp(v * 127.5f + 127.5f, 0.0f, 255.0f)))
                    : 0;
        }
    glGenTextures(1, &result.texture);
    glBindTexture(GL_TEXTURE_2D, result.texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, img.width, img.height, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
}

int Studio(const Flux2Config& initial, bool smoke, bool auto_generate, bool exit_after)
{
    Generator generator;
    Flux2Config config = initial;
    std::array<char, 2048> model{}, output{}, cache{};
    bool cache_changed = false;
    const auto cache_utf8 = initial.text_encoder.ep_cache_dir.parent_path().u8string();
    std::snprintf(cache.data(), cache.size(), "%s", reinterpret_cast<const char*>(cache_utf8.c_str()));
    std::array<char, 8192> prompt{};
    const auto model_utf8 = config.text_encoder.model_path.parent_path().parent_path().u8string();
    std::snprintf(model.data(), model.size(), "%s", reinterpret_cast<const char*>(model_utf8.c_str()));
    std::snprintf(output.data(), output.size(), "%s", config.output_path.string().c_str());
    std::snprintf(prompt.data(), prompt.size(), "%s", config.prompt.c_str());
    int streaming_mode = 0;  // Auto / Manual / Off; independent of session configuration.
    int budget = 50;
    int count = static_cast<int>(config.num_images);
    int encoder = config.text_encoder.variant == Flux2TextEncoder::Qwen3_4BFp8Cudnn
                      ? 2
                      : config.text_encoder.variant == Flux2TextEncoder::Qwen3_4B
                      ? 0
                      : 1;
    int decoder = config.vae.small_decoder ? 1 : 0;
    int precision = config.transformer.precision == "bf16" ? 0 : config.transformer.precision == "fp16" ? 1 : config.transformer.precision == "fp8" ? 2 : 3;
    const char* precisions[] = {"bf16", "fp16", "fp8", "nvfp4"};
    const char* backends[] = {"CPU", "CUDA", "DirectX", "DirectX CIG", "Vulkan", "Vulkan CIG"};
    int backend = static_cast<int>(config.processing);
    int provider = config.provider == Flux2ExecutionProvider::Cpu ? 0 : 1;
    std::vector<Result> results;
    int selected = -1, frames = 0;
    bool launched = false;
    int exit_code = 0;
    GLFWwindow* window = glfwGetCurrentContext();
    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
        ImGui::Begin("Flux2 Studio", nullptr,
                     ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize);
        ImGui::TextUnformatted("DIN Deploy - FLUX.2-klein Interactive Studio");
        ImGui::Separator();
        bool busy, failed;
        int completed, total;
        std::string status;
        size_t used_mb, total_mb;
        {
            std::lock_guard lock(generator.mutex);
            busy = generator.busy;
            failed = generator.failed;
            status = generator.status;
            completed = generator.completed;
            total = generator.total;
            used_mb = generator.used_mb;
            total_mb = generator.total_mb;
            for (auto& result : generator.ready)
            {
                results.push_back(std::move(result));
                selected = static_cast<int>(results.size()) - 1;
            }
            generator.ready.clear();
        }
        if (launched && !busy && exit_after)
        {
            exit_code = failed ? 1 : 0;
            glfwSetWindowShouldClose(window, true);
        }
        ImGui::BeginChild("controls", ImVec2(430, 0), true);
        ImGui::BeginDisabled(busy);
        ImGui::InputText("Model root", model.data(), model.size());
        cache_changed |= ImGui::InputText("Cache root", cache.data(), cache.size());
        ImGui::InputText("Save directory", output.data(), output.size());
        ImGui::TextUnformatted("Prompt");
        ImGui::InputTextMultiline("##prompt", prompt.data(), prompt.size(), ImVec2(-1, 100));
        ImGui::RadioButton("Qwen3-4B", &encoder, 0);
#if defined(DIN_FLUX2_QWEN3_FP8)
        ImGui::RadioButton("Qwen3-4B FP8 cuDNN (experimental)", &encoder, 2);
#endif
        const bool translator_exists =
            model[0] && std::filesystem::is_regular_file(std::filesystem::u8path(model.data()) /
                                                         "text_encoder_translator/model.onnx");
        ImGui::BeginDisabled(!translator_exists);
        ImGui::RadioButton("Qwen3-0.6B + translator", &encoder, 1);
        ImGui::EndDisabled();
        if (!translator_exists)
            ImGui::TextWrapped("Translator ONNX is missing from this model root.");
        ImGui::Combo("Precision", &precision, precisions, IM_ARRAYSIZE(precisions));
        if (ImGui::BeginCombo("VAE decoder", decoder == 0 ? "Full" : "Small"))
        {
            if (ImGui::Selectable("Full", decoder == 0))
                decoder = 0;
            const bool small_exists = model[0] && std::filesystem::is_regular_file(
                std::filesystem::u8path(model.data()) / "vae_decoder_small/model.onnx");
            ImGui::BeginDisabled(!small_exists);
            if (ImGui::Selectable("Small", decoder == 1))
                decoder = 1;
            ImGui::EndDisabled();
            ImGui::EndCombo();
        }
        ImGui::Combo("Provider", &provider, "CPU\0TensorRT RTX\0");
        if (provider == 0)
        {
            backend = 0;
            streaming_mode = 0;
        }
        if (ImGui::BeginCombo("Processing", backends[backend]))
        {
            for (int i = 0; i < 6; ++i)
            {
                if (!IsFlux2BackendAvailable(static_cast<Flux2ProcessingBackend>(i)) || (provider == 0 && i != 0))
                    continue;
                if (ImGui::Selectable(backends[i], backend == i))
                    backend = i;
            }
            ImGui::EndCombo();
        }
        if (backend != static_cast<int>(Flux2ProcessingBackend::Cuda) && config.rng == din::common::Rng::CudaPhilox)
            config.rng = din::common::Rng::CpuPhilox;
        const char* rng_names[] = {"cpu-std", "cuda-philox", "cpu-philox"};
        if (ImGui::BeginCombo("RNG", rng_names[static_cast<int>(config.rng)]))
        {
            for (int i = 0; i < 3; ++i)
            {
                const bool disabled = i == 1 && backend != static_cast<int>(Flux2ProcessingBackend::Cuda);
                ImGui::BeginDisabled(disabled);
                if (ImGui::Selectable(rng_names[i], static_cast<int>(config.rng) == i))
                    config.rng = static_cast<din::common::Rng>(i);
                ImGui::EndDisabled();
            }
            ImGui::EndCombo();
        }
        ImGui::BeginDisabled(provider == 0);
        ImGui::Combo("Weight streaming", &streaming_mode, "Auto\0Manual\0Off\0");
        if (streaming_mode == 1)
            ImGui::SliderInt("Resident weights %", &budget, 10, 100);
        ImGui::EndDisabled();
        ImGui::InputScalar("Seed", ImGuiDataType_U32, &config.seed);
        ImGui::SliderInt("Denoise steps", &config.steps, 1, 50);
        ImGui::InputInt("Width", &config.width, 16, 128);
        ImGui::InputInt("Height", &config.height, 16, 128);
        const bool resolution_valid = IsFlux2ResolutionValid(config.width, config.height);
        if (!resolution_valid)
            ImGui::TextWrapped("Use multiples of 16: width 32-3840, height 32-2160.");
        ImGui::SliderInt("Images", &count, 1, 16);
        const bool paths_valid = model[0] && (!cache_changed || cache[0]) && resolution_valid;
        ImGui::BeginDisabled(!paths_valid);
        bool generate = ImGui::Button("Generate", ImVec2(-1, 35));
        bool random = ImGui::Button("Random sweep", ImVec2(-1, 30));
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        if (!busy && paths_valid && (generate || random || (auto_generate && !launched)))
        {
            for (auto& result : results)
                if (result.texture)
                    glDeleteTextures(1, &result.texture);
            results.clear();
            selected = -1;
            const auto model_root = std::filesystem::u8path(model.data());
            config.output_path = output.data();
            config.prompt = prompt.data();
            const auto cache_namespace = CacheNamespace(model_root);
            const auto cache_root =
                (cache_changed ? std::filesystem::u8path(cache.data()) / "runtime" : initial.text_encoder.ep_cache_dir) /
                cache_namespace;
            const auto context_root =
                (cache_changed ? std::filesystem::u8path(cache.data()) / "ep_context" : initial.text_encoder.ep_context_dir) /
                cache_namespace;
            config.text_encoder.variant = encoder == 2
                                              ? Flux2TextEncoder::Qwen3_4BFp8Cudnn
                                              : encoder == 0
                                              ? Flux2TextEncoder::Qwen3_4B
                                              : Flux2TextEncoder::Qwen3_06BTranslator;
            config.transformer.precision = precisions[precision];
            config.vae.small_decoder = decoder == 1;
            config.num_images = static_cast<unsigned int>(count);
            config.processing = static_cast<Flux2ProcessingBackend>(backend);
            config.provider = provider == 0 ? Flux2ExecutionProvider::Cpu : Flux2ExecutionProvider::TrtRtx;
            config.transformer.initial_weight_streaming_budget = provider == 0 ? "" : "-1";
            ConfigureFlux2Models(config, model_root, cache_root, context_root);
            Flux2GenerationOptions generation;
            generation.steps = config.steps;
            generation.rng = config.rng;
            if (provider != 0 && streaming_mode != 0)
                generation.weight_streaming_budget = streaming_mode == 1 ? std::to_string(budget) + "%" : "0";
            generator.Submit({config, generation, random});
            launched = true;
        }
        ImGui::ProgressBar(static_cast<float>(completed) / std::max(total, 1), ImVec2(-1, 0));
        ImGui::TextWrapped("%s", status.c_str());
        if (provider != 0 && total_mb)
            ImGui::Text("Device memory: %zu / %zu MiB", used_mb, total_mb);
        if (selected >= 0)
        {
            const auto& t = results[selected].image.timings;
            ImGui::Separator();
            ImGui::Text("Encode %.0f ms | RNG %.0f ms", t.encode_ms, t.rng_ms);
            ImGui::Text("Denoise %.0f ms (%.0f ms/step)", t.denoise_ms, t.per_step_ms);
            ImGui::Text("Decode %.0f ms | Total %.2f s", t.decode_ms, t.total_ms / 1000);
        }
        ImGui::EndChild();
        ImGui::SameLine();
        ImGui::BeginChild("images", ImVec2(0, 0), true);
        for (auto& result : results)
            if (!result.texture)
                Upload(result);
        ImGui::BeginChild("preview", ImVec2(0, -115), false);
        if (selected >= 0)
        {
            const auto available = ImGui::GetContentRegionAvail();
            const auto& image = results[selected].image;
            const float scale = std::max(0.001f, std::min(available.x / image.width, available.y / image.height));
            ImGui::Image(static_cast<ImTextureID>(results[selected].texture),
                         ImVec2(image.width * scale, image.height * scale));
        }
        else
            ImGui::TextDisabled("Generated images will appear here.");
        ImGui::EndChild();
        ImGui::BeginChild("thumbnails", ImVec2(0, 110), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (int i = 0; i < static_cast<int>(results.size()); ++i)
        {
            if (i)
                ImGui::SameLine();
            ImGui::PushID(i);
            ImGui::BeginGroup();
            const auto& image = results[i].image;
            const float scale = 72.0f / std::max(image.width, image.height);
            if (ImGui::ImageButton("image", static_cast<ImTextureID>(results[i].texture),
                                   ImVec2(image.width * scale, image.height * scale)))
                selected = i;
            ImGui::Text("%u", results[i].seed);
            ImGui::TextDisabled("%dx%d", image.width, image.height);
            ImGui::EndGroup();
            ImGui::PopID();
        }
        ImGui::EndChild();
        ImGui::EndChild();
        ImGui::End();
        ImGui::Render();
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        glViewport(0, 0, width, height);
        glClearColor(0.09f, 0.09f, 0.10f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window);
        if (smoke && ++frames >= 3)
            break;
    }
    for (auto& result : results)
        if (result.texture)
            glDeleteTextures(1, &result.texture);
    return exit_code;
}
}  // namespace

int main(int argc, char** argv)
{
    GLFWwindow* window = nullptr;
    bool imgui = false, glfw_backend = false, gl_backend = false;
    int result = 1;
    try
    {
        argparse::ArgumentParser args("din_flux2_ui");
#ifdef _WIN32
        const wchar_t* local_app_data = _wgetenv(L"LOCALAPPDATA");
        if (!local_app_data || !*local_app_data)
            throw std::runtime_error("LOCALAPPDATA is not set; cannot determine the default cache directory");
        const auto cache_root = std::filesystem::path(local_app_data) / "din_deploy";
#else
        const auto cache_root = std::filesystem::path("/tmp/din_deploy/cache");
#endif
        args.add_argument("--model-dir").default_value(std::string{});
        args.add_argument("--output").default_value(std::string{});
        const auto runtime_cache_utf8 = (cache_root / "runtime").u8string();
        const auto context_cache_utf8 = (cache_root / "ep_context").u8string();
        args.add_argument("--ep-cache")
            .default_value(std::string(reinterpret_cast<const char*>(runtime_cache_utf8.c_str())));
        args.add_argument("--ep-context-dir")
            .default_value(std::string(reinterpret_cast<const char*>(context_cache_utf8.c_str())));
        args.add_argument("--prompt").default_value(std::string(DEFAULT_PROMPT));
        args.add_argument("--encoder").default_value(std::string("auto")).choices(
            "auto", "4b", "translator", "fp8-cudnn");
        args.add_argument("--decoder").default_value(std::string("full")).choices("full", "small");
        args.add_argument("--precision").default_value(std::string("bf16")).choices("bf16", "fp16", "fp8", "nvfp4");
        args.add_argument("--width").default_value(1024).scan<'i', int>();
        args.add_argument("--height").default_value(1024).scan<'i', int>();
        args.add_argument("--smoke-test").default_value(false).implicit_value(true);
        args.add_argument("--auto-generate").default_value(false).implicit_value(true);
        args.add_argument("--exit-after-generation").default_value(false).implicit_value(true);
        args.parse_args(argc, argv);
        Flux2Config config;
        config.width = args.get<int>("--width");
        config.height = args.get<int>("--height");
        if (!IsFlux2ResolutionValid(config.width, config.height))
            throw std::invalid_argument("Resolution must be a multiple of 16 from 32x32 through 3840x2160");
        const std::filesystem::path model_root = args.get<std::string>("--model-dir");
        if (model_root.empty() && args.get<bool>("--auto-generate"))
            throw std::runtime_error("--auto-generate requires --model-dir");
        config.output_path = args.get<std::string>("--output");
        config.text_encoder.ep_cache_dir = std::filesystem::u8path(args.get<std::string>("--ep-cache"));
        config.text_encoder.ep_context_dir = std::filesystem::u8path(args.get<std::string>("--ep-context-dir"));
        std::filesystem::create_directories(config.text_encoder.ep_cache_dir);
        std::filesystem::create_directories(config.text_encoder.ep_context_dir);
        config.prompt = args.get<std::string>("--prompt");
        config.transformer.precision = args.get<std::string>("--precision");
        config.vae.small_decoder = args.get<std::string>("--decoder") == "small";
        config.num_images = 1;
        const auto encoder = args.get<std::string>("--encoder");
        const bool translator =
            encoder == "translator" ||
            (encoder == "auto" && !model_root.empty() &&
             std::filesystem::is_regular_file(model_root / "text_encoder_translator/model.onnx"));
        config.text_encoder.variant = encoder == "fp8-cudnn"
                                          ? Flux2TextEncoder::Qwen3_4BFp8Cudnn
                                          : translator
                                          ? Flux2TextEncoder::Qwen3_06BTranslator
                                          : Flux2TextEncoder::Qwen3_4B;
        config.transformer.initial_weight_streaming_budget = "-1";
        ConfigureFlux2Models(config, model_root, config.text_encoder.ep_cache_dir, config.text_encoder.ep_context_dir);
        if (!glfwInit())
            throw std::runtime_error("GLFW initialization failed");
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 2);
        window = glfwCreateWindow(1280, 850, "DIN Flux2 Studio", nullptr, nullptr);
        if (!window)
            throw std::runtime_error("OpenGL 3.2 window creation failed");
        glfwMakeContextCurrent(window);
        glfwSwapInterval(1);
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        imgui = true;
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        glfw_backend = ImGui_ImplGlfw_InitForOpenGL(window, true);
        gl_backend = ImGui_ImplOpenGL3_Init("#version 130");
        if (!glfw_backend || !gl_backend)
            throw std::runtime_error("ImGui graphics initialization failed");
        result = Studio(config, args.get<bool>("--smoke-test"), args.get<bool>("--auto-generate"),
                        args.get<bool>("--exit-after-generation"));
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
    }
    if (gl_backend)
        ImGui_ImplOpenGL3_Shutdown();
    if (glfw_backend)
        ImGui_ImplGlfw_Shutdown();
    if (imgui)
        ImGui::DestroyContext();
    if (window)
        glfwDestroyWindow(window);
    glfwTerminate();
    return result;
}
