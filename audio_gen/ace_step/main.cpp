// SPDX-License-Identifier: Apache-2.0
#include <fstream>
#include <iostream>
#include <iterator>

#include "ace_step.h"
#include "argparse/argparse.hpp"
#include "audio.h"

int main(int argc, char** argv)
{
    using namespace din::audio;
    try
    {
        ace_step::Config config;
        ace_step::Song song;
        argparse::ArgumentParser parser("din_ace_step_cli");
        parser.add_argument("caption").help("Style of the song, for example \"warm lo-fi hip hop, soft piano\"");
        parser.add_argument("--lyrics").help("UTF-8 text file with lyrics; the song is instrumental without it");
        parser.add_argument("--language").default_value(song.language).help("Lyrics language code, for example en");
        parser.add_argument("--duration").default_value(song.seconds).scan<'i', int>().help("Seconds, at most 600");
        parser.add_argument("--bpm").default_value(song.bpm).scan<'i', int>().help("0 lets the model choose");
        parser.add_argument("--key").default_value(song.key).help("For example \"A minor\"");
        parser.add_argument("--time-signature").default_value(song.time_signature).help("Beats per bar: 2, 3, 4 or 6");
        parser.add_argument("--seed").default_value(song.seed).scan<'u', uint64_t>();
        parser.add_argument("--output").default_value(std::string{"song.wav"});
        parser.add_argument("--model-dir").default_value(config.model_dir.string());
        parser.add_argument("--provider").default_value(config.provider).choices("cpu", "trt-rtx");
        parser.add_argument("--ep-cache").default_value(config.ep_cache_dir.string());
        parser.add_argument("--ep-context-dir").default_value(config.ep_context_dir.string());
        parser.parse_args(argc, argv);
        config.model_dir = parser.get<std::string>("--model-dir");
        config.provider = parser.get<std::string>("--provider");
        config.ep_cache_dir = parser.get<std::string>("--ep-cache");
        config.ep_context_dir = parser.get<std::string>("--ep-context-dir");
        song.caption = parser.get<std::string>("caption");
        song.language = parser.get<std::string>("--language");
        song.seconds = parser.get<int>("--duration");
        song.bpm = parser.get<int>("--bpm");
        song.key = parser.get<std::string>("--key");
        song.time_signature = parser.get<std::string>("--time-signature");
        song.seed = parser.get<uint64_t>("--seed");
        if (const auto path = parser.present("--lyrics"))
        {
            std::ifstream file(*path);
            if (!file)
                throw std::runtime_error("Cannot read " + *path);
            song.lyrics.assign(std::istreambuf_iterator<char>(file), {});
        }
        const auto result = ace_step::Generate(song, config);
        din::io::SaveWav(parser.get<std::string>("--output"), result.samples, 2, result.sample_rate);
        std::cerr << "Encoded the prompt in " << result.encode_seconds << " s, generated in "
                  << result.diffusion_seconds << " s, decoded in " << result.decode_seconds
                  << " s, including model loading\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "ACE-Step: " << error.what() << '\n';
        return 1;
    }
}
