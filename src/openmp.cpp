#include "benchmark.hpp"
#include <omp.h>

int main(int argc, char** argv) {
    try {
        if (argc < 4 || argc > 5)
            throw std::runtime_error(
                "Usage: openmp fnv COUNT THREADS | "
                "openmp pbkdf2 COUNT THREADS ITERATIONS"
            );

        const std::string algorithm = argv[1];
        const bool is_fnv = algorithm == "fnv";

        if ((!is_fnv && algorithm != "pbkdf2") ||
            argc != (is_fnv ? 4 : 5))
            throw std::runtime_error("Invalid arguments");

        const auto count = std::stoull(argv[2]);
        const int threads = std::stoi(argv[3]);
        const int iterations = is_fnv ? 1 : std::stoi(argv[4]);

        if (count == 0 || count > 1000000 ||
            threads < 1 || threads > omp_get_num_procs() ||
            iterations < 1)
            throw std::runtime_error("Invalid parameters");

        omp_set_dynamic(0);

        const auto records = load_records(count);
        const std::size_t width = is_fnv ? 8 : 32;

        std::vector<unsigned char> output(count * width);

        int failed = 0;
        int actual_threads = 0;

        const auto start = std::chrono::steady_clock::now();

        #pragma omp parallel num_threads(threads) reduction(|:failed)
        {
            #pragma omp single
            actual_threads = omp_get_num_threads();

            if (is_fnv) {
                #pragma omp for schedule(static)
                for (std::size_t i = 0; i < count; ++i)
                    fnv1a(records[i], output.data() + i * width);
            } else {
                #pragma omp for schedule(static)
                for (std::size_t i = 0; i < count; ++i) {
                    if (!pbkdf2(
                        records[i],
                        iterations,
                        output.data() + i * width
                    ))
                        failed = 1;
                }
            }
        }

        const auto end = std::chrono::steady_clock::now();

        if (failed)
            throw std::runtime_error("PBKDF2 failed");

        const double seconds =
            std::chrono::duration<double>(end - start).count();

        print_result(
            algorithm,
            "openmp",
            actual_threads,
            count,
            iterations,
            seconds,
            output
        );

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
