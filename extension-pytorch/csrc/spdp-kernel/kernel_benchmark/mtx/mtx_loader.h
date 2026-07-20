#ifndef SPDP_KERNEL_BENCHMARK_MTX_LOADER_H_
#define SPDP_KERNEL_BENCHMARK_MTX_LOADER_H_

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mtx_bench {

struct CooEntry {
    int row;
    int col;
    float value;
};

struct CsrMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_offsets;
    std::vector<int> col_indices;
    std::vector<float> values;

    size_t nnz() const { return values.size(); }

    double sparsity_percent() const {
        if (rows <= 0 || cols <= 0) {
            return 0.0;
        }
        const double total = static_cast<double>(rows) * static_cast<double>(cols);
        return (1.0 - static_cast<double>(values.size()) / total) * 100.0;
    }
};

inline bool IsCommentOrEmpty(const std::string& line) {
    const size_t pos = line.find_first_not_of(" \t\r\n");
    return pos == std::string::npos || line[pos] == '%';
}

inline std::string ToLower(std::string in) {
    for (char& c : in) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return in;
}

inline float ComplexToScalar(float real_part, float /*imag_part*/) {
    // Keep behavior aligned with tools/mtx_to_tcbc.py default (--complex-mode real).
    return real_part;
}

inline void AddMatrixEntry(std::vector<CooEntry>* entries,
                           int row,
                           int col,
                           float value,
                           const std::string& symmetry) {
    constexpr float kZeroEps = 1e-30f;

    if (symmetry == "skew-symmetric" && row == col) {
        // Diagonal of a skew-symmetric matrix must be zero.
        return;
    }

    if (std::fabs(value) > kZeroEps) {
        entries->push_back({row, col, value});
    }
    if (symmetry == "general" || row == col) {
        return;
    }

    float mirrored = value;
    if (symmetry == "skew-symmetric") {
        mirrored = -mirrored;
    }
    if (std::fabs(mirrored) > kZeroEps) {
        entries->push_back({col, row, mirrored});
    }
}

class DataTokenReader {
public:
    DataTokenReader(std::ifstream* file, int current_line) : file_(file), line_no_(current_line) {}

    bool Next(std::string* token, int* token_line) {
        while (true) {
            if (line_stream_ >> *token) {
                if (token_line) {
                    *token_line = line_no_;
                }
                return true;
            }

            std::string line;
            if (!std::getline(*file_, line)) {
                return false;
            }
            ++line_no_;
            if (IsCommentOrEmpty(line)) {
                continue;
            }
            line_stream_.clear();
            line_stream_.str(line);
        }
    }

private:
    std::ifstream* file_ = nullptr;
    int line_no_ = 0;
    std::istringstream line_stream_;
};

inline CsrMatrix BuildCsrFromSortedCoo(int rows, int cols, const std::vector<CooEntry>& entries) {
    CsrMatrix out;
    out.rows = rows;
    out.cols = cols;
    out.row_offsets.assign(static_cast<size_t>(rows) + 1, 0);
    out.col_indices.resize(entries.size());
    out.values.resize(entries.size());

    if (entries.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("nnz exceeds int32 range required by benchmark backends");
    }

    for (const auto& e : entries) {
        if (out.row_offsets[static_cast<size_t>(e.row) + 1] == std::numeric_limits<int>::max()) {
            throw std::runtime_error("row nnz exceeds int32 range");
        }
        out.row_offsets[static_cast<size_t>(e.row) + 1] += 1;
    }
    for (int r = 0; r < rows; ++r) {
        const int64_t prefix = static_cast<int64_t>(out.row_offsets[static_cast<size_t>(r)]) +
                               static_cast<int64_t>(out.row_offsets[static_cast<size_t>(r) + 1]);
        if (prefix > std::numeric_limits<int>::max()) {
            throw std::runtime_error("CSR row offset exceeds int32 range");
        }
        out.row_offsets[static_cast<size_t>(r) + 1] = static_cast<int>(prefix);
    }

    std::vector<int> cursor = out.row_offsets;
    for (const auto& e : entries) {
        const int idx = cursor[static_cast<size_t>(e.row)]++;
        out.col_indices[static_cast<size_t>(idx)] = e.col;
        out.values[static_cast<size_t>(idx)] = e.value;
    }
    return out;
}

inline CsrMatrix LoadMatrixMarketAsCsr(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Failed to open mtx file: " + path);
    }

    std::string line;
    if (!std::getline(file, line)) {
        throw std::runtime_error("Empty mtx file: " + path);
    }
    int line_no = 1;

    std::istringstream header(line);
    std::string banner, object, format, field, symmetry;
    header >> banner >> object >> format >> field >> symmetry;
    banner = ToLower(banner);
    object = ToLower(object);
    format = ToLower(format);
    field = ToLower(field);
    symmetry = ToLower(symmetry);

    if (banner != "%%matrixmarket" || object != "matrix") {
        throw std::runtime_error("Invalid MatrixMarket header in: " + path);
    }
    if (format != "coordinate" && format != "array") {
        throw std::runtime_error("Unsupported MatrixMarket format: " + format);
    }
    if (field != "pattern" && field != "real" && field != "integer" && field != "complex") {
        throw std::runtime_error("Unsupported MatrixMarket field type: " + field);
    }
    if (format == "array" && field == "pattern") {
        throw std::runtime_error("MatrixMarket array format does not support pattern field");
    }
    if (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric" &&
        symmetry != "hermitian") {
        throw std::runtime_error("Unsupported MatrixMarket symmetry type: " + symmetry);
    }

    bool found_size_line = false;
    while (std::getline(file, line)) {
        ++line_no;
        if (!IsCommentOrEmpty(line)) {
            found_size_line = true;
            break;
        }
    }
    if (!found_size_line) {
        throw std::runtime_error("Missing MatrixMarket size line: " + path);
    }

    int rows = 0;
    int cols = 0;
    int64_t declared_nnz = 0;
    const bool coordinate = (format == "coordinate");
    {
        std::istringstream dims(line);
        if (coordinate) {
            dims >> rows >> cols >> declared_nnz;
            if (!dims || rows < 0 || cols < 0 || declared_nnz < 0) {
                throw std::runtime_error("Invalid MatrixMarket size line: " + line);
            }
        } else {
            dims >> rows >> cols;
            if (!dims || rows < 0 || cols < 0) {
                throw std::runtime_error("Invalid MatrixMarket size line: " + line);
            }
            declared_nnz = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
        }
    }
    if (symmetry != "general" && rows != cols) {
        throw std::runtime_error("Symmetric/skew/hermitian MatrixMarket input must be square");
    }

    std::vector<CooEntry> entries;
    if (declared_nnz > 0) {
        const int64_t reserve64 = declared_nnz * ((symmetry == "general") ? 1 : 2);
        if (reserve64 > 0 && reserve64 <= static_cast<int64_t>(std::numeric_limits<size_t>::max())) {
            entries.reserve(static_cast<size_t>(reserve64));
        }
    }

    if (coordinate) {
        while (std::getline(file, line)) {
            ++line_no;
            if (IsCommentOrEmpty(line)) {
                continue;
            }
            std::istringstream iss(line);
            int row_1b = 0;
            int col_1b = 0;
            if (!(iss >> row_1b >> col_1b)) {
                continue;
            }

            float value = 1.0f;
            if (field == "real") {
                if (!(iss >> value)) {
                    throw std::runtime_error("Failed to parse MatrixMarket real value line: " + line);
                }
            } else if (field == "integer") {
                long long v = 0;
                if (!(iss >> v)) {
                    throw std::runtime_error("Failed to parse MatrixMarket integer value line: " + line);
                }
                value = static_cast<float>(v);
            } else if (field == "complex") {
                float real_part = 0.0f;
                float imag_part = 0.0f;
                if (!(iss >> real_part >> imag_part)) {
                    throw std::runtime_error("Failed to parse MatrixMarket complex value line: " + line);
                }
                value = ComplexToScalar(real_part, imag_part);
            }

            if (row_1b <= 0 || row_1b > rows || col_1b <= 0 || col_1b > cols) {
                throw std::runtime_error("MatrixMarket index out of bounds in line: " + line);
            }
            const int row = row_1b - 1;
            const int col = col_1b - 1;
            AddMatrixEntry(&entries, row, col, value, symmetry);
        }
    } else {
        DataTokenReader token_reader(&file, line_no);
        const int64_t total_values = static_cast<int64_t>(rows) * static_cast<int64_t>(cols);
        for (int64_t idx = 0; idx < total_values; ++idx) {
            std::string token;
            int token_line = 0;

            float value = 0.0f;
            if (field == "real") {
                if (!token_reader.Next(&token, &token_line)) {
                    throw std::runtime_error("Unexpected EOF while reading MatrixMarket array data: " + path);
                }
                value = std::stof(token);
            } else if (field == "integer") {
                if (!token_reader.Next(&token, &token_line)) {
                    throw std::runtime_error("Unexpected EOF while reading MatrixMarket array data: " + path);
                }
                value = static_cast<float>(std::stoll(token));
            } else if (field == "complex") {
                std::string imag_token;
                int imag_line = 0;
                if (!token_reader.Next(&token, &token_line) || !token_reader.Next(&imag_token, &imag_line)) {
                    throw std::runtime_error("Unexpected EOF while reading MatrixMarket complex array data: " + path);
                }
                const float real_part = std::stof(token);
                const float imag_part = std::stof(imag_token);
                value = ComplexToScalar(real_part, imag_part);
            } else {
                throw std::runtime_error("Unsupported array field type: " + field);
            }

            const int row = static_cast<int>(idx % static_cast<int64_t>(rows));
            const int col = static_cast<int>(idx / static_cast<int64_t>(rows));
            AddMatrixEntry(&entries, row, col, value, symmetry);
        }
    }

    std::sort(entries.begin(), entries.end(), [](const CooEntry& a, const CooEntry& b) {
        if (a.row != b.row) return a.row < b.row;
        return a.col < b.col;
    });

    constexpr float kZeroEps = 1e-30f;
    std::vector<CooEntry> merged;
    merged.reserve(entries.size());
    for (const auto& e : entries) {
        if (!merged.empty() && merged.back().row == e.row && merged.back().col == e.col) {
            merged.back().value += e.value;
        } else {
            merged.push_back(e);
        }
    }
    merged.erase(std::remove_if(merged.begin(),
                                merged.end(),
                                [](const CooEntry& e) { return std::fabs(e.value) <= kZeroEps; }),
                 merged.end());

    return BuildCsrFromSortedCoo(rows, cols, merged);
}

}  // namespace mtx_bench

#endif  // SPDP_KERNEL_BENCHMARK_MTX_LOADER_H_
