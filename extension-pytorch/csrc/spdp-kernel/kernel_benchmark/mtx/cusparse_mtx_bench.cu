#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse_v2.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "mtx_loader.h"

#define CHECK_CUDA(expr)                                                                                       \
    do {                                                                                                       \
        const cudaError_t err__ = (expr);                                                                      \
        if (err__ != cudaSuccess) {                                                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__) << " at " << __FILE__ << ":"            \
                      << __LINE__ << std::endl;                                                                \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

#define CHECK_CUSPARSE(expr)                                                                                   \
    do {                                                                                                       \
        const cusparseStatus_t status__ = (expr);                                                              \
        if (status__ != CUSPARSE_STATUS_SUCCESS) {                                                             \
            std::cerr << "cuSPARSE error: " << cusparseGetErrorString(status__) << " (" << status__           \
                      << ") at " << __FILE__ << ":" << __LINE__ << std::endl;                                 \
            std::exit(1);                                                                                      \
        }                                                                                                      \
    } while (0)

struct Options {
    std::string mtx_path;
    std::string csv_path;
    int N = 1;
    int warmup = 5;
    int bench = 50;
};

static void PrintUsage(const char* prog) {
    std::cerr << "Usage: " << prog
              << " --mtx <file> [--N 1] [--warmup 5] [--bench 50] [--csv <file>]\n";
}

static bool ParseArgs(int argc, char** argv, Options* opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mtx" && i + 1 < argc) {
            opts->mtx_path = argv[++i];
        } else if (arg == "--N" && i + 1 < argc) {
            opts->N = std::stoi(argv[++i]);
        } else if (arg == "--warmup" && i + 1 < argc) {
            opts->warmup = std::stoi(argv[++i]);
        } else if (arg == "--bench" && i + 1 < argc) {
            opts->bench = std::stoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            opts->csv_path = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            return false;
        }
    }
    return !opts->mtx_path.empty() && opts->N > 0 && opts->warmup >= 0 && opts->bench > 0;
}

static void FillRandomHalf(std::vector<half>* out) {
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (half& h : *out) {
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

static void AppendCsvRow(const std::string& csv_path,
                         const std::string& matrix_name,
                         int64_t nnz,
                         double dense_tflops) {
    std::ifstream check(csv_path);
    const bool file_exists = check.good();
    check.close();

    std::ofstream out(csv_path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open CSV file: " + csv_path);
    }
    if (!file_exists) {
        out << "Matrix_name,nnz,Dense_TFLOPS\n";
    }
    out << matrix_name << "," << nnz << "," << std::fixed << std::setprecision(6) << dense_tflops << "\n";
}

int main(int argc, char** argv) {
    Options opts;
    if (!ParseArgs(argc, argv, &opts)) {
        PrintUsage(argv[0]);
        return 1;
    }

    try {
        const auto csr = mtx_bench::LoadMatrixMarketAsCsr(opts.mtx_path);
        const int64_t nnz = static_cast<int64_t>(csr.nnz());
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[info] loaded " << opts.mtx_path << " M=" << csr.rows << " K=" << csr.cols
                  << " nnz=" << nnz << " sparsity=" << csr.sparsity_percent() << "%\n";

        std::vector<half> values_half(csr.values.size());
        for (size_t i = 0; i < csr.values.size(); ++i) {
            values_half[i] = __float2half(csr.values[i]);
        }
        std::vector<half> B_host(static_cast<size_t>(csr.cols) * static_cast<size_t>(opts.N));
        FillRandomHalf(&B_host);

        int* d_row_offsets = nullptr;
        int* d_col_indices = nullptr;
        half* d_values = nullptr;
        half* d_B = nullptr;
        half* d_C = nullptr;
        void* d_workspace = nullptr;

        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_row_offsets), csr.row_offsets.size() * sizeof(int)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_col_indices), csr.col_indices.size() * sizeof(int)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_values), values_half.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_B), B_host.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_C),
                              static_cast<size_t>(csr.rows) * static_cast<size_t>(opts.N) * sizeof(half)));

        CHECK_CUDA(cudaMemcpy(d_row_offsets,
                              csr.row_offsets.data(),
                              csr.row_offsets.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_col_indices,
                              csr.col_indices.data(),
                              csr.col_indices.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(
            d_values, values_half.data(), values_half.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, B_host.data(), B_host.size() * sizeof(half), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(
            d_C, 0, static_cast<size_t>(csr.rows) * static_cast<size_t>(opts.N) * sizeof(half)));

        cusparseHandle_t handle = nullptr;
        cusparseSpMatDescr_t SpMatA = nullptr;
        cusparseDnMatDescr_t DnMatB = nullptr;
        cusparseDnMatDescr_t DnMatC = nullptr;
        CHECK_CUSPARSE(cusparseCreate(&handle));
        CHECK_CUSPARSE(cusparseSetStream(handle, 0));

        CHECK_CUSPARSE(cusparseCreateCsr(&SpMatA,
                                         static_cast<int64_t>(csr.rows),
                                         static_cast<int64_t>(csr.cols),
                                         nnz,
                                         d_row_offsets,
                                         d_col_indices,
                                         d_values,
                                         CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_32I,
                                         CUSPARSE_INDEX_BASE_ZERO,
                                         CUDA_R_16F));
        CHECK_CUSPARSE(cusparseCreateDnMat(&DnMatB,
                                           static_cast<int64_t>(csr.cols),
                                           static_cast<int64_t>(opts.N),
                                           static_cast<int64_t>(csr.cols),
                                           d_B,
                                           CUDA_R_16F,
                                           CUSPARSE_ORDER_COL));
        CHECK_CUSPARSE(cusparseCreateDnMat(&DnMatC,
                                           static_cast<int64_t>(csr.rows),
                                           static_cast<int64_t>(opts.N),
                                           static_cast<int64_t>(csr.rows),
                                           d_C,
                                           CUDA_R_16F,
                                           CUSPARSE_ORDER_COL));

        const float alpha = 1.0f;
        const float beta = 0.0f;
        size_t workspace_size = 0;
        const cusparseSpMMAlg_t algo = CUSPARSE_SPMM_CSR_ALG1;

        CHECK_CUSPARSE(cusparseSpMM_bufferSize(handle,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               CUSPARSE_OPERATION_NON_TRANSPOSE,
                                               &alpha,
                                               SpMatA,
                                               DnMatB,
                                               &beta,
                                               DnMatC,
                                               CUDA_R_32F,
                                               algo,
                                               &workspace_size));
        if (workspace_size > 0) {
            CHECK_CUDA(cudaMalloc(&d_workspace, workspace_size));
        }

        for (int i = 0; i < opts.warmup; ++i) {
            CHECK_CUSPARSE(cusparseSpMM(handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &alpha,
                                        SpMatA,
                                        DnMatB,
                                        &beta,
                                        DnMatC,
                                        CUDA_R_32F,
                                        algo,
                                        d_workspace));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < opts.bench; ++i) {
            CHECK_CUSPARSE(cusparseSpMM(handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &alpha,
                                        SpMatA,
                                        DnMatB,
                                        &beta,
                                        DnMatC,
                                        CUDA_R_32F,
                                        algo,
                                        d_workspace));
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
        elapsed_ms /= static_cast<float>(opts.bench);

        const double dense_tflops =
            (static_cast<double>(csr.rows) * static_cast<double>(opts.N) * static_cast<double>(csr.cols) * 2.0) /
            (elapsed_ms / 1000.0) / 1e12;

        std::cout << "[result] time_ms=" << elapsed_ms << " dense_tflops=" << dense_tflops << std::endl;
        if (!opts.csv_path.empty()) {
            AppendCsvRow(opts.csv_path, MatrixNameFromPath(opts.mtx_path), nnz, dense_tflops);
        }

        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
        CHECK_CUSPARSE(cusparseDestroySpMat(SpMatA));
        CHECK_CUSPARSE(cusparseDestroyDnMat(DnMatB));
        CHECK_CUSPARSE(cusparseDestroyDnMat(DnMatC));
        CHECK_CUSPARSE(cusparseDestroy(handle));
        CHECK_CUDA(cudaFree(d_row_offsets));
        CHECK_CUDA(cudaFree(d_col_indices));
        CHECK_CUDA(cudaFree(d_values));
        CHECK_CUDA(cudaFree(d_B));
        CHECK_CUDA(cudaFree(d_C));
        if (d_workspace) CHECK_CUDA(cudaFree(d_workspace));
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
