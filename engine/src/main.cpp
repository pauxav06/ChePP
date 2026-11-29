#include "engine.h"

#include <iostream>
#include <sstream>

using namespace chepp;

int
main(int argc, char** argv) {
    attacks::init();

    auto network = nnue::NetworkHandle::load_embedded();
    if (!network.has_value()) {
        fmt::println(stderr, "error: failed to load network: {}", network.error());
        return 1;
    }
    // "--tune" as first argument exposes the search parameters as UCI options
    const bool tune = argc > 1 && std::string_view{argv[1]} == "--tune";
    if (tune) {
        --argc;
        ++argv;
    }
    auto engine = UCIEngine::create(std::move(*network), UCIEngine::Options{.enable_tuning = tune});
    if (!engine.has_value()) {
        fmt::println(stderr, "error: failed to start engine: {}", engine.error());
        return 1;
    }

    if (argc == 1) {
        return (*engine)->loop(std::cin);
    }
    std::stringstream commands{};
    for (int i{1}; i < argc; ++i) {
        commands << argv[i] << std::endl;
    }
    return (*engine)->loop(commands);
}
