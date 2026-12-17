#pragma once
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>
#include <openssl/sha.h>

using Record = std::array<char, 32>;
inline constexpr unsigned char SALT[] = "hpc-synthetic-salt";

inline std::vector<Record> load_records(std::size_t count) {
    std::ifstream file("data/synthetic.txt");

    if (!file)
        throw std::runtime_error("Cannot open synthetic dataset");

    std::vector<Record> records(count);
    std::string line;

    for (auto& record : records) {
        if (!std::getline(file, line) || line.size() != record.size())
            throw std::runtime_error("Missing or invalid dataset record");

        for (std::size_t j = 0; j < record.size(); ++j)
            record[j] = line[j];
    }

    return records;
}

inline void fnv1a(const Record& record, unsigned char* out) {
    std::uint64_t hash = 14695981039346656037ULL;

    for (unsigned char c : record) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }

    for (int j = 0; j < 8; ++j)
        out[j] = static_cast<unsigned char>(hash >> (8 * j));
}

inline bool pbkdf2(const Record& record, int iterations,
                   unsigned char* out) {
    return PKCS5_PBKDF2_HMAC(
        record.data(),
        static_cast<int>(record.size()),
        SALT,
        sizeof(SALT) - 1,
        iterations,
        EVP_sha256(),
        32,
        out
    ) == 1;
}

inline void print_result(
    const std::string& algorithm,
    const std::string& backend,
    int workers,
    std::size_t count,
    int iterations,
    double seconds,
    const std::vector<unsigned char>& output
) {
    unsigned char digest[SHA256_DIGEST_LENGTH];

    if (!SHA256(output.data(), output.size(), digest))
        throw std::runtime_error("Checksum failed");

    std::cout
        << "algorithm,backend,workers,records,iterations,"
        << "seconds,records_per_second,checksum\n";

    std::cout << algorithm << ','
              << backend << ','
              << workers << ','
              << count << ','
              << iterations << ','
              << std::fixed << std::setprecision(9)
              << seconds << ','
              << count / seconds << ',';

    for (unsigned char byte : digest)
        std::cout << std::hex
                  << std::setw(2)
                  << std::setfill('0')
                  << static_cast<int>(byte);

    std::cout << '\n';
}
