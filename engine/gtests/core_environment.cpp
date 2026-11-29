#include "core.h"

#include <gtest/gtest.h>

namespace {
struct CoreEnvironment : ::testing::Environment {
    void SetUp() override { chepp::attacks::init(); }
};

[[maybe_unused]] ::testing::Environment* const core_environment =
    ::testing::AddGlobalTestEnvironment(new CoreEnvironment);
} // namespace
