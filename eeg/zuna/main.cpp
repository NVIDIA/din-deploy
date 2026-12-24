// SPDX-License-Identifier: Apache-2.0
#include <iostream>

#include "argparse/argparse.hpp"
#include "zuna.h"

int main(int argc, char** argv)
{
    using namespace din::eeg;
    try
    {
        zuna::Config config;
        argparse::ArgumentParser parser("din_zuna_cli");
        parser.add_argument("eeg").help("CSV written by model_export/convert_eeg.py");
        parser.add_argument("--repair")
            .nargs(argparse::nargs_pattern::at_least_one)
            .required()
            .help("Channels to rebuild");
        parser.add_argument("--output").default_value(std::string{"repaired.csv"});
        parser.add_argument("--model-dir").default_value(config.model_dir.string());
        parser.add_argument("--provider").default_value(config.provider).choices("cpu", "trt-rtx");
        parser.add_argument("--ep-cache").default_value(config.ep_cache_dir.string());
        parser.add_argument("--ep-context-dir").default_value(config.ep_context_dir.string());
        parser.add_argument("--window")
            .default_value(config.window_seconds)
            .scan<'g', float>()
            .help("Seconds per window");
        parser.add_argument("--steps").default_value(config.steps).scan<'i', int>();
        parser.add_argument("--seed").default_value(config.seed).scan<'u', uint64_t>();
        parser.parse_args(argc, argv);
        config.model_dir = parser.get<std::string>("--model-dir");
        config.provider = parser.get<std::string>("--provider");
        config.ep_cache_dir = parser.get<std::string>("--ep-cache");
        config.ep_context_dir = parser.get<std::string>("--ep-context-dir");
        config.window_seconds = parser.get<float>("--window");
        config.steps = parser.get<int>("--steps");
        config.seed = parser.get<uint64_t>("--seed");
        const std::filesystem::path input = parser.get<std::string>("eeg"),
                                    output = parser.get<std::string>("--output");
        if (std::filesystem::exists(output) && std::filesystem::equivalent(input, output))
            throw std::invalid_argument("--output must not be the input recording");
        auto recording = zuna::LoadRecording(input);
        const auto timing = zuna::Repair(recording, parser.get<std::vector<std::string>>("--repair"), config);
        zuna::SaveRecording(output, recording);
        std::cerr << "Loaded in " << timing.load_seconds << " s, repaired " << timing.windows << " windows in "
                  << timing.process_seconds << " s\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ZUNA: " << error.what() << '\n';
        return 1;
    }
}
