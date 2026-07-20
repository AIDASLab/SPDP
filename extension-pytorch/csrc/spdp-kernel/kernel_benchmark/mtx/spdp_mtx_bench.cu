#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../build/SpMM_API.cuh"
#include "../spmm_test_utils.h"

#ifdef CHECK_CUDA
#undef CHECK_CUDA
#endif

struct TcbcHeader {
    uint64_t M;
    uint64_t K;
    uint64_t M_pad;
    uint64_t K_pad;
    uint64_t num_tiles;
    uint64_t num_vals;
    uint64_t num_bitmap_words;
};

struct TcbcData {
    TcbcHeader meta{};
    std::vector<half> compressed_val;
    std::vector<int> tile_offsets;
    std::vector<uint32_t> col_info;
    std::vector<uint64_t> bitmap;
};

struct Options {
    std::string tcbc_path;
    std::string csv_path;
    int N = 1;
    int split_k = 1;
    int dp = 0;
    int warmup = 5;
    int bench = 50;
};

#define CHECK_CUDA(expr)                                                                          \
    do {                                                                                          \
        cudaError_t _err = (expr);                                                                \
        if (_err != cudaSuccess) {                                                                \
            std::cerr << "CUDA error " << cudaGetErrorString(_err) << " at " << __FILE__ << ":"   \
                      << __LINE__ << std::endl;                                                   \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

static TcbcData ReadTcbc(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open " + path);
    }
    char magic[4];
    uint32_t version = 0;
    TcbcData out{};
    f.read(magic, 4);
    f.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    if (std::string(magic, 4) != "TCBC" || version != 1) {
        throw std::runtime_error("Invalid TCBC header");
    }
    f.read(reinterpret_cast<char*>(&out.meta.M), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.K), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.M_pad), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.K_pad), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.num_tiles), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.num_vals), sizeof(uint64_t));
    f.read(reinterpret_cast<char*>(&out.meta.num_bitmap_words), sizeof(uint64_t));

    f.seekg(0, std::ios::end);
    const std::streamoff file_size = f.tellg();
    constexpr std::streamoff kHeaderBytes = 4 + 4 + 7 * 8;  // magic + version + 7x uint64_t
    if (file_size < kHeaderBytes) {
        throw std::runtime_error("Invalid TCBC file (too small): " + path);
    }
    const uint64_t compressed_bytes = out.meta.num_vals * sizeof(half);
    const uint64_t tile_offsets_bytes = (out.meta.num_tiles + 1) * sizeof(int);
    const uint64_t bitmap_bytes = out.meta.num_bitmap_words * sizeof(uint64_t);
    const uint64_t fixed_payload_bytes = compressed_bytes + tile_offsets_bytes + bitmap_bytes;
    const std::streamoff payload_bytes = file_size - kHeaderBytes;
    if (payload_bytes < static_cast<std::streamoff>(fixed_payload_bytes)) {
        throw std::runtime_error("Invalid TCBC payload size (truncated): " + path);
    }
    const uint64_t col_info_bytes = static_cast<uint64_t>(payload_bytes) - fixed_payload_bytes;
    if (col_info_bytes % sizeof(uint32_t) != 0) {
        throw std::runtime_error("Invalid TCBC col_info size (not uint32 aligned): " + path);
    }
    const uint64_t col_info_count = col_info_bytes / sizeof(uint32_t);
    if (out.meta.num_tiles == 0 || (col_info_count % out.meta.num_tiles) != 0) {
        throw std::runtime_error("Invalid TCBC col_info count vs num_tiles: " + path);
    }
    const uint64_t cols_per_tile = col_info_count / out.meta.num_tiles;
    if (cols_per_tile != 16) {
        throw std::runtime_error("Unsupported TCBC layout for v3 bench (expected 16 cols/tile, got " +
                                 std::to_string(cols_per_tile) + "): " + path);
    }
    f.seekg(kHeaderBytes, std::ios::beg);

    out.compressed_val.resize(out.meta.num_vals);
    out.tile_offsets.resize(out.meta.num_tiles + 1);
    out.col_info.resize(col_info_count);
    out.bitmap.resize(out.meta.num_bitmap_words);

    auto read_exact = [&](void* dst, uint64_t bytes, const char* label) {
        f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        if (!f) {
            const std::streamsize got = f.gcount();
            throw std::runtime_error("Unexpected EOF while reading " + path + " at " + label + " (expected " +
                                     std::to_string(bytes) + " bytes, got " + std::to_string(got) + ")");
        }
    };

    read_exact(out.compressed_val.data(), out.meta.num_vals * sizeof(half), "compressed_val");
    read_exact(out.tile_offsets.data(), out.tile_offsets.size() * sizeof(int), "tile_offsets");
    read_exact(out.col_info.data(), out.col_info.size() * sizeof(uint32_t), "col_info");
    read_exact(out.bitmap.data(), out.bitmap.size() * sizeof(uint64_t), "bitmap");
    return out;
}

static void FillRandomHalf(std::vector<half>& buf) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (auto& h : buf) {
        h = __float2half(dist(gen));
    }
}

static std::string MatrixNameFromPath(const std::string& path) {
    const size_t slash_pos = path.find_last_of("/\\");
    std::string file_name = (slash_pos == std::string::npos) ? path : path.substr(slash_pos + 1);
    const size_t dot_pos = file_name.find_last_of('.');
    if (dot_pos != std::string::npos) {
        file_name = file_name.substr(0, dot_pos);
    }
    return file_name;
}

static uint64_t CountNnzFromBitmap(const std::vector<uint64_t>& bitmap) {
    uint64_t nnz = 0;
    for (const uint64_t word : bitmap) {
        nnz += static_cast<uint64_t>(__builtin_popcountll(static_cast<unsigned long long>(word)));
    }
    return nnz;
}

static void AppendCsvRow(const std::string& csv_path,
                         const std::string& matrix_name,
                         uint64_t m,
                         uint64_t k,
                         uint64_t nnz,
                         int dp,
                         double dense_tflops) {
    std::ifstream check(csv_path);
    const bool file_exists = check.good();
    check.close();

    std::ofstream out(csv_path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open CSV file: " + csv_path);
    }
    if (!file_exists) {
        out << "Matrix_name,M,K,nnz,DP,Dense_TFLOPS\n";
    }
    out << matrix_name << "," << m << "," << k << "," << nnz << "," << dp << "," << dense_tflops << "\n";
}

static void PrintUsage(const char* prog) {
    std::cout << "Usage: " << prog
              << " --tcbc <file> [--N 1 (fixed)] [--splitk 1] [--dp 0] [--warmup 5] [--bench 50] [--csv <file>]\n";
}

static bool ParseArgs(int argc, char** argv, Options* opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--tcbc" && i + 1 < argc) {
            opts->tcbc_path = argv[++i];
        } else if (arg == "--N" && i + 1 < argc) {
            opts->N = std::stoi(argv[++i]);
        } else if (arg == "--splitk" && i + 1 < argc) {
            opts->split_k = std::stoi(argv[++i]);
        } else if (arg == "--dp" && i + 1 < argc) {
            opts->dp = std::stoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            opts->warmup = std::stoi(argv[++i]);
        } else if (arg == "--bench" && i + 1 < argc) {
            opts->bench = std::stoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            opts->csv_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    return !opts->tcbc_path.empty() && opts->N > 0 && opts->split_k > 0 && opts->dp >= 0 && opts->warmup >= 0 &&
           opts->bench > 0;
}

int main(int argc, char** argv) {
    Options opts;
    if (!ParseArgs(argc, argv, &opts)) {
        PrintUsage(argv[0]);
        return 1;
    }
    if (opts.N != 1) {
        std::cerr << "[error] spdp_mtx_bench is configured for v3 N=1 only. Received --N " << opts.N << "\n";
        return 1;
    }

    try {
        auto data = ReadTcbc(opts.tcbc_path);
        const uint64_t nnz = CountNnzFromBitmap(data.bitmap);
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[info] loaded " << opts.tcbc_path << " M=" << data.meta.M << " K=" << data.meta.K
                  << " M_pad=" << data.meta.M_pad << " K_pad=" << data.meta.K_pad
                  << " nnz=" << nnz << " tiles=" << data.meta.num_tiles << " vals=" << data.meta.num_vals << "\n";

        // Host buffers for B and output
        size_t k = data.meta.K_pad;
        size_t m = data.meta.M_pad;
        size_t n = static_cast<size_t>(opts.N);
        std::vector<half> B_host(k * n);
        FillRandomHalf(B_host);

        half threshold = __float2half(0.0f);
        uint64_t* bitmap_B_cpu = nullptr;
        if (opts.N == 1 && opts.dp > 0) {
            threshold = InitInputBitmap_CST_BM(&bitmap_B_cpu, B_host.data(), static_cast<int>(k), opts.dp);
            apply_bitmap_mask_half(B_host.data(), B_host.data(), static_cast<int>(k), bitmap_B_cpu);
        }

        // Device allocations
        half* d_compressed = nullptr;
        int* d_tile_offsets = nullptr;
        uint32_t* d_col_info = nullptr;
        uint64_t* d_bitmap = nullptr;
        half* d_B = nullptr;
        half* d_C = nullptr;
        half* d_workspace = nullptr;

        CHECK_CUDA(cudaMalloc(&d_compressed, data.meta.num_vals * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_tile_offsets, data.tile_offsets.size() * sizeof(int)));
        CHECK_CUDA(cudaMalloc(&d_col_info, data.col_info.size() * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_bitmap, data.bitmap.size() * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_B, B_host.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_C, m * n * sizeof(half)));
        CHECK_CUDA(cudaMalloc(&d_workspace, m * n * opts.split_k * sizeof(half)));

        CHECK_CUDA(cudaMemcpy(d_compressed, data.compressed_val.data(),
                              data.meta.num_vals * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_tile_offsets, data.tile_offsets.data(),
                              data.tile_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_col_info, data.col_info.data(),
                              data.col_info.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bitmap, data.bitmap.data(),
                              data.bitmap.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, B_host.data(), B_host.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_C, 0, m * n * sizeof(half)));
        CHECK_CUDA(cudaMemset(d_workspace, 0, m * n * opts.split_k * sizeof(half)));

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);

        for (int i = 0; i < opts.warmup; ++i) {
            col_hgemv_launcher_v3(
                0, d_compressed, d_tile_offsets, d_col_info, threshold, d_bitmap, d_B, d_C,
                d_workspace, static_cast<unsigned int>(m), static_cast<unsigned int>(k),
                static_cast<unsigned int>(opts.split_k), nullptr);
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        cudaEventRecord(start);
        for (int i = 0; i < opts.bench; ++i) {
            col_hgemv_launcher_v3(
                0, d_compressed, d_tile_offsets, d_col_info, threshold, d_bitmap, d_B, d_C,
                d_workspace, static_cast<unsigned int>(m), static_cast<unsigned int>(k),
                static_cast<unsigned int>(opts.split_k), nullptr);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        ms /= static_cast<float>(opts.bench);
        const double dense_tflops = (static_cast<double>(m) * n * k * 2.0) / (ms / 1000.0) / 1e12;
        std::cout << "[result] time_ms=" << ms << " dense_tflops=" << dense_tflops << std::endl;
        if (!opts.csv_path.empty()) {
            AppendCsvRow(
                opts.csv_path, MatrixNameFromPath(opts.tcbc_path), data.meta.M, data.meta.K, nnz, opts.dp, dense_tflops);
        }

        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        CHECK_CUDA(cudaFree(d_compressed));
        CHECK_CUDA(cudaFree(d_tile_offsets));
        CHECK_CUDA(cudaFree(d_col_info));
        CHECK_CUDA(cudaFree(d_bitmap));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
        CHECK_CUDA(cudaFree(d_workspace));
        if (bitmap_B_cpu) free(bitmap_B_cpu);
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
