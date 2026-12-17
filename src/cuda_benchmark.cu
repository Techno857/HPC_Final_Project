#include "benchmark.hpp"
#include <cuda_runtime.h>

static_assert(sizeof(Record) == 32);

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void fnv_kernel(
    const unsigned char* input,
    unsigned char* output,
    std::size_t count
) {
    const std::size_t i =
        blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= count)
        return;

    std::uint64_t hash = 14695981039346656037ULL;

    for (int j = 0; j < 32; ++j) {
        hash ^= input[i * 32 + j];
        hash *= 1099511628211ULL;
    }

    for (int j = 0; j < 8; ++j)
        output[i * 8 + j] =
            static_cast<unsigned char>(hash >> (8 * j));
}

int main(int argc, char** argv) {
    try {
        if (argc != 5 || std::string(argv[1]) != "fnv")
            throw std::runtime_error(
                "Usage: cuda fnv COUNT BLOCK_SIZE e2e|kernel"
            );

        const auto count = std::stoull(argv[2]);
        const int block_size = std::stoi(argv[3]);
        const std::string mode = argv[4];

        if (count == 0 || count > 1000000 ||
            (block_size != 128 &&
             block_size != 256 &&
             block_size != 512) ||
            (mode != "e2e" && mode != "kernel"))
            throw std::runtime_error("Invalid parameters");

        const auto records = load_records(count);

        const std::size_t input_bytes = count * 32;
        const std::size_t output_bytes = count * 8;

        std::vector<unsigned char> output(output_bytes);

        unsigned char* d_input = nullptr;
        unsigned char* d_output = nullptr;

        check_cuda(cudaMalloc(
            reinterpret_cast<void**>(&d_input),
            input_bytes
        ));

        check_cuda(cudaMalloc(
            reinterpret_cast<void**>(&d_output),
            output_bytes
        ));

        cudaEvent_t kernel_start, kernel_stop;

        check_cuda(cudaEventCreate(&kernel_start));
        check_cuda(cudaEventCreate(&kernel_stop));

        const unsigned int blocks =
            (count + block_size - 1) / block_size;

        const auto start = std::chrono::steady_clock::now();

        check_cuda(cudaMemcpy(
            d_input,
            records.data(),
            input_bytes,
            cudaMemcpyHostToDevice
        ));

        check_cuda(cudaEventRecord(kernel_start));

        fnv_kernel<<<blocks, block_size>>>(
            d_input,
            d_output,
            count
        );

        check_cuda(cudaGetLastError());
        check_cuda(cudaEventRecord(kernel_stop));

        check_cuda(cudaMemcpy(
            output.data(),
            d_output,
            output_bytes,
            cudaMemcpyDeviceToHost
        ));

        const auto end = std::chrono::steady_clock::now();

        check_cuda(cudaEventSynchronize(kernel_stop));

        float kernel_ms = 0.0f;

        check_cuda(cudaEventElapsedTime(
            &kernel_ms,
            kernel_start,
            kernel_stop
        ));

        const double e2e_seconds =
            std::chrono::duration<double>(end - start).count();

        const double kernel_seconds = kernel_ms / 1000.0;

        check_cuda(cudaEventDestroy(kernel_start));
        check_cuda(cudaEventDestroy(kernel_stop));
        check_cuda(cudaFree(d_input));
        check_cuda(cudaFree(d_output));

        print_result(
            "fnv",
            mode == "e2e" ? "cuda_e2e" : "cuda_kernel",
            block_size,
            count,
            1,
            mode == "e2e" ? e2e_seconds : kernel_seconds,
            output
        );

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
