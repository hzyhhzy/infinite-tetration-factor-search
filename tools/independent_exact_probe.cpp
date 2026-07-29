#include "fast2power.hpp"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

// Small validation adapter used by the independent Python oracle.  Build the
// independent_exact_probe target, then pass candidate integers on the command
// line.
//
// Output columns:
//   p prime base-q3 q<=10000 exact-classic exact-incremental tower(p-1)
int main(int argc, char** argv) {
    using fast2power::u64;
    try {
        if (argc > 1 && std::string(argv[1]) == "--prime-only") {
            for (int index = 2; index < argc; ++index) {
                const u64 value = std::stoull(argv[index]);
                std::cout
                    << value << ' '
                    << static_cast<int>(
                        fast2power::is_prime(value)
                    )
                    << '\n';
            }
            return EXIT_SUCCESS;
        }
        if (argc > 1 && std::string(argv[1]) == "--tower-only") {
            fast2power::initialize_tower_cache(1'000'000);
            for (int index = 2; index < argc; ++index) {
                const u64 modulus = std::stoull(argv[index]);
                std::cout
                    << modulus << ' '
                    << fast2power::tower_mod(modulus)
                    << '\n';
            }
            return EXIT_SUCCESS;
        }
        if (
            argc > 1 &&
            std::string(argv[1]) == "--projection-only"
        ) {
            fast2power::initialize_tower_cache(1'000'000);
            for (int index = 2; index < argc; ++index) {
                const u64 p = std::stoull(argv[index]);
                std::cout
                    << p << ' '
                    << static_cast<int>(
                        fast2power::cpu_projection_test(
                            p, 0, 43
                        )
                    ) << ' '
                    << static_cast<int>(
                        fast2power::
                            cpu_three_primary_projection_test(p)
                    ) << ' '
                    << static_cast<int>(
                        fast2power::cpu_projection_test(
                            p, 12, 10'000
                        )
                    )
                    << '\n';
            }
            return EXIT_SUCCESS;
        }
        fast2power::initialize_tower_cache(1'000'000);
        for (int index = 1; index < argc; ++index) {
            const u64 p = std::stoull(argv[index]);
            const bool prime = fast2power::is_prime(p);
            const bool base =
                fast2power::cpu_projection_test(p, 0, 43);
            const bool projected =
                fast2power::cpu_projection_test(p, 12, 10'000);
            const bool classic =
                projected &&
                fast2power::is_exact_factor(
                    p, 12, 10'000, 0
                );
            const bool incremental =
                projected &&
                fast2power::is_exact_factor_incremental(
                    p, 12, 10'000, 0
                );
            std::cout
                << p << ' '
                << static_cast<int>(prime) << ' '
                << static_cast<int>(base) << ' '
                << static_cast<int>(projected) << ' '
                << static_cast<int>(classic) << ' '
                << static_cast<int>(incremental) << ' '
                << fast2power::tower_mod(p - 1)
                << '\n';
        }
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
