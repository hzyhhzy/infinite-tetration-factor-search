#include "fast2power.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using fast2power::u64;
    if (argc > 1 && std::string(argv[1]) == "--overflow-test") {
        try {
            fast2power::initialize_tower_cache(
                std::numeric_limits<std::uint32_t>::max()
            );
        } catch (const std::invalid_argument&) {
            std::cout << "maximum odd cache limit rejected: PASS\n";
            return EXIT_SUCCESS;
        }
        std::cerr << "maximum odd cache limit was not rejected\n";
        return EXIT_FAILURE;
    }
    const std::uint32_t limit = argc > 1
        ? static_cast<std::uint32_t>(std::stoul(argv[1]))
        : 100'000;

    std::vector<u64> uncached(limit / 2);
    for (std::uint32_t odd = 1; odd < limit; odd += 2) {
        uncached[odd >> 1] = fast2power::tower_mod(odd);
    }

    fast2power::initialize_tower_cache(limit);
    std::uint64_t mismatches = 0;
    for (std::uint32_t odd = 1; odd < limit; odd += 2) {
        const u64 cached = fast2power::tower_mod(odd);
        const u64 expected = uncached[odd >> 1];
        if (cached != expected) {
            if (mismatches < 32) {
                std::cout << "mismatch modulus=" << odd
                          << " uncached=" << expected
                          << " cached=" << cached << '\n';
            }
            ++mismatches;
        }
    }
    std::cout << "limit=" << limit
              << " mismatches=" << mismatches << '\n';
    return mismatches == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
