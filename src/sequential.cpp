#include "benchmark.hpp"

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4)
            throw std::runtime_error(
                "Usage: sequential fnv COUNT | "
                "sequential pbkdf2 COUNT ITERATIONS"
            );

        const std::string algorithm = argv[1];
        const bool is_fnv = algorithm == "fnv";

        if ((!is_fnv && algorithm != "pbkdf2") ||
            argc != (is_fnv ? 3 : 4))
            throw std::runtime_error("Invalid algorithm or arguments");

        const auto count = std::stoull(argv[2]);
        const int iterations = is_fnv ? 1 : std::stoi(argv[3]);

        if (count == 0 || count > 1000000 || iterations < 1)
            throw std::runtime_error(
                "Invalid record count or iteration count"
            );

        const auto records = load_records(count);
        const std::size_t width = is_fnv ? 8 : 32;

        std::vector<unsigned char> output(count * width);

        const auto start = std::chrono::steady_clock::now();

        if (is_fnv) {
            for (std::size_t i = 0; i < count; ++i)
                fnv1a(records[i], output.data() + i * width);
        } else {
            for (std::size_t i = 0; i < count; ++i)
                if (!pbkdf2(
                    records[i],
                    iterations,
                    output.data() + i * width
                ))
                    throw std::runtime_error("PBKDF2 failed");
        }

        const auto end = std::chrono::steady_clock::now();

        const double seconds =
            std::chrono::duration<double>(end - start).count();

        print_result(
            algorithm,
            "sequential",
            1,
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
