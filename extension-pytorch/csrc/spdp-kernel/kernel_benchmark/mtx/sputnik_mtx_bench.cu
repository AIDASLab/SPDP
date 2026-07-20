#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../sputnik_utils.h"
#include "mtx_loader.h"
#include "sputnik/sputnik.h"

#define CHECK_CUDA(expr)                                                                                       \
    do {                                                                                                       \
        const cudaError_t err__ = (expr);                                                                      \
        if (err__ != cudaSuccess) {                                                                            \
            std::cerr << "CUDA error: " << cudaGetErrorString(err__) << " at " << __FILE__ << ":"            \
                      << __LINE__ << std::endl;                                                                \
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

static void PadSparseRows(const std::vector<int>& row_offsets,
                          const std::vector<int>& col_indices,
                          const std::vector<float>& values,
                          int row_padding,
                          std::vector<int>* row_offsets_out,
                          std::vector<int>* col_indices_out,
                          std::vector<float>* values_out) {
    CHECK_GE(row_padding, 1);
    CHECK_EQ(col_indices.size(), values.size());

    row_offsets_out->clear();
    col_indices_out->clear();
    values_out->clear();
    row_offsets_out->reserve(row_offsets.size());
    row_offsets_out->push_back(0);

    int offset = 0;
    for (size_t row = 0; row + 1 < row_offsets.size(); ++row) {
        const int start = row_offsets[row];
        const int end = row_offsets[row + 1];
        CHECK_LE(start, end);
        for (int idx = start; idx < end; ++idx) {
            values_out->push_back(values[idx]);
            col_indices_out->push_back(col_indices[idx]);
            ++offset;
        }

        const int residue = offset % row_padding;
        const int to_add = (row_padding - residue) % row_padding;
        const int padding_col = (end > start) ? col_indices[end - 1] : 0;
        for (int i = 0; i < to_add; ++i) {
            values_out->push_back(0.0f);
            col_indices_out->push_back(padding_col);
            ++offset;
        }
        row_offsets_out->push_back(offset);
    }
}

class SparseMatrixFromCsr final : public sputnik_utils::SparseMatrix {
public:
    SparseMatrixFromCsr(int rows,
                        int cols,
                        const std::vector<int>& row_offsets,
                        const std::vector<int>& col_indices,
                        const std::vector<float>& values,
                        sputnik_utils::Swizzle row_swizzle = sputnik_utils::IDENTITY,
                        int pad_rows_to = 4) {
        CHECK_EQ(static_cast<int>(row_offsets.size()), rows + 1);
        CHECK_EQ(col_indices.size(), values.size());

        rows_ = rows;
        columns_ = cols;
        nonzeros_ = static_cast<int>(values.size());
        pad_rows_to_ = pad_rows_to;
        row_swizzle_ = row_swizzle;
        weight_distribution_ = sputnik_utils::RANDOM_UNIFORM;

        std::vector<int> padded_row_offsets;
        std::vector<int> padded_col_indices;
        std::vector<float> padded_values;
        PadSparseRows(
            row_offsets, col_indices, values, pad_rows_to_, &padded_row_offsets, &padded_col_indices, &padded_values);

        num_elements_with_padding_ = padded_row_offsets.back();
        values_ = new float[num_elements_with_padding_];
        column_indices_ = new int[num_elements_with_padding_];
        row_offsets_ = new int[rows_ + 1];
        row_indices_ = new int[rows_];

        std::memcpy(values_, padded_values.data(), sizeof(float) * num_elements_with_padding_);
        std::memcpy(column_indices_, padded_col_indices.data(), sizeof(int) * num_elements_with_padding_);
        std::memcpy(row_offsets_, padded_row_offsets.data(), sizeof(int) * (rows_ + 1));

        if (row_swizzle_ == sputnik_utils::IDENTITY) {
            sputnik_utils::IdentityRowSwizzle(rows_, row_offsets_, row_indices_);
        } else {
            sputnik_utils::SortedRowSwizzle(rows_, row_offsets_, row_indices_);
        }
    }
};

int main(int argc, char** argv) {
    Options opts;
    if (!ParseArgs(argc, argv, &opts)) {
        PrintUsage(argv[0]);
        return 1;
    }

    try {
        const auto csr = mtx_bench::LoadMatrixMarketAsCsr(opts.mtx_path);
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "[info] loaded " << opts.mtx_path << " M=" << csr.rows << " K=" << csr.cols
                  << " nnz=" << csr.nnz() << " sparsity=" << csr.sparsity_percent() << "%\n";

        const int64_t rhs_elements = static_cast<int64_t>(csr.cols) * static_cast<int64_t>(opts.N);
        const int64_t out_elements = static_cast<int64_t>(csr.rows) * static_cast<int64_t>(opts.N);
        if ((rhs_elements % 2) != 0 || (out_elements % 2) != 0) {
            throw std::runtime_error("Sputnik half2 path requires (K*N) and (M*N) to be even");
        }

        SparseMatrixFromCsr sparse_matrix(
            csr.rows, csr.cols, csr.row_offsets, csr.col_indices, csr.values, sputnik_utils::IDENTITY, 4);
        sputnik_utils::CudaSparseMatrix<half2> sparse_matrix_gpu(sparse_matrix);

        std::vector<half> B_col_major(static_cast<size_t>(csr.cols) * static_cast<size_t>(opts.N));
        std::vector<half> B_transposed(static_cast<size_t>(csr.cols) * static_cast<size_t>(opts.N));
        FillRandomHalf(&B_col_major);
        for (int k = 0; k < csr.cols; ++k) {
            for (int n = 0; n < opts.N; ++n) {
                B_transposed[static_cast<size_t>(k) * static_cast<size_t>(opts.N) + static_cast<size_t>(n)] =
                    B_col_major[static_cast<size_t>(k) + static_cast<size_t>(n) * static_cast<size_t>(csr.cols)];
            }
        }

        half* d_B_transposed = nullptr;
        half* d_C = nullptr;
        CHECK_CUDA(cudaMalloc(
            reinterpret_cast<void**>(&d_B_transposed), B_transposed.size() * sizeof(half)));
        CHECK_CUDA(cudaMalloc(reinterpret_cast<void**>(&d_C),
                              static_cast<size_t>(csr.rows) * static_cast<size_t>(opts.N) * sizeof(half)));
        CHECK_CUDA(cudaMemcpy(d_B_transposed,
                              B_transposed.data(),
                              B_transposed.size() * sizeof(half),
                              cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(
            d_C, 0, static_cast<size_t>(csr.rows) * static_cast<size_t>(opts.N) * sizeof(half)));

        for (int i = 0; i < opts.warmup; ++i) {
            CUDA_CALL(sputnik::CudaSpmm(csr.rows,
                                        csr.cols,
                                        opts.N,
                                        sparse_matrix_gpu.NumElementsWithPadding(),
                                        sparse_matrix_gpu.RowIndices(),
                                        sparse_matrix_gpu.Values(),
                                        sparse_matrix_gpu.RowOffsets(),
                                        sparse_matrix_gpu.ColumnIndices(),
                                        reinterpret_cast<half2*>(d_B_transposed),
                                        reinterpret_cast<half2*>(d_C),
                                        0));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        cudaEvent_t start = nullptr;
        cudaEvent_t stop = nullptr;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
        CHECK_CUDA(cudaEventRecord(start));
        for (int i = 0; i < opts.bench; ++i) {
            CUDA_CALL(sputnik::CudaSpmm(csr.rows,
                                        csr.cols,
                                        opts.N,
                                        sparse_matrix_gpu.NumElementsWithPadding(),
                                        sparse_matrix_gpu.RowIndices(),
                                        sparse_matrix_gpu.Values(),
                                        sparse_matrix_gpu.RowOffsets(),
                                        sparse_matrix_gpu.ColumnIndices(),
                                        reinterpret_cast<half2*>(d_B_transposed),
                                        reinterpret_cast<half2*>(d_C),
                                        0));
        }
        CHECK_CUDA(cudaEventRecord(stop));
        CHECK_CUDA(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
        elapsed_ms /= static_cast<float>(opts.bench);

        const double dense_tflops =
            (static_cast<double>(csr.rows) * static_cast<double>(opts.N) * static_cast<double>(csr.cols) * 2.0) /
            (elapsed_ms / 1000.0) / 1e12;

        std::cout << "[result] time_ms=" << elapsed_ms << " dense_tflops=" << dense_tflops
                  << " padded_nnz=" << sparse_matrix_gpu.NumElementsWithPadding() << std::endl;
        if (!opts.csv_path.empty()) {
            AppendCsvRow(
                opts.csv_path, MatrixNameFromPath(opts.mtx_path), static_cast<int64_t>(csr.nnz()), dense_tflops);
        }

        CHECK_CUDA(cudaEventDestroy(start));
        CHECK_CUDA(cudaEventDestroy(stop));
        CHECK_CUDA(cudaFree(d_B_transposed));
        CHECK_CUDA(cudaFree(d_C));
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
