#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>


/*
 * CSR x CSR -> CSR SpGEMM (row-wise / Gustavson, one thread per row of A).
 *
 * Every row i of C is the union of the rows B[k, :] for each A[i, k] != 0.
 * We accumulate that union in a per-row open-addressing hash table that lives
 * in a global-memory workspace. The steps are:
 *
 *   1. table_size_kernel     upper bound on nnz(C[i, :]) -> hash table size
 *   2. (host) cumsum         table offsets into the workspace
 *   3. hash_accumulate_kernel  accumulate A[i,k]*B[k,j] into row i's table,
 *                              count distinct columns -> row_nnz[i]
 *   4. (host) cumsum         C's row pointer (crow)
 *   5. compact_kernel        write occupied slots to (key = i*n + j, value)
 *   6. (host) sort by key    puts the columns of every row in ascending order
 *
 * Nothing here needs B's columns to be sorted, and the output has sorted
 * columns, so results can be fed straight back in as A or B.
 * Numerically-cancelled entries are kept as explicit zeros (same as cuSPARSE).
 */

// ---- BEGIN KERNELS ----
namespace {

constexpr int kThreads = 256;

// x >= 2
__device__ __forceinline__
int64_t next_pow2(int64_t x)
{
    return static_cast<int64_t>(1) << (64 - __clzll(x - 1));
}

// Multiplicative hash, takes the HIGH bits so power-of-two column strides
// don't all land in the same slot. table_size must be a power of two >= 2.
__device__ __forceinline__
int64_t hash_slot(int64_t col, int shift)
{
    return static_cast<int64_t>(
        (static_cast<uint64_t>(col) * 0x9E3779B97F4A7C15ull) >> shift);
}


__global__ void table_size_kernel(
    const int64_t* __restrict__ a_crow,
    const int64_t* __restrict__ a_col,
    const int64_t* __restrict__ b_crow,
    int64_t n,
    int64_t* __restrict__ table_size)
{
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }

    // Upper bound on distinct columns in C[row, :]: every product could land
    // in a new column, but there are only n columns in total.
    int64_t upper = 0;
    for (int64_t ae = a_crow[row]; ae < a_crow[row + 1]; ++ae) {
        const int64_t k = a_col[ae];
        upper += b_crow[k + 1] - b_crow[k];
    }
    if (upper > n) {
        upper = n;
    }

    // Load factor <= 0.5, so linear probing always terminates.
    table_size[row] = (upper == 0) ? 0 : next_pow2(2 * upper);
}


template <typename scalar_t>
__global__ void hash_accumulate_kernel(
    const int64_t* __restrict__ a_crow,
    const int64_t* __restrict__ a_col,
    const scalar_t* __restrict__ a_values,

    const int64_t* __restrict__ b_crow,
    const int64_t* __restrict__ b_col,
    const scalar_t* __restrict__ b_values,

    int64_t n,
    const int64_t* __restrict__ table_size,
    const int64_t* __restrict__ table_offset,
    int64_t* __restrict__ table_keys,     // pre-filled with -1 (= empty)
    scalar_t* __restrict__ table_vals,    // uninitialised is fine
    int64_t* __restrict__ row_nnz)
{
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }

    const int64_t size = table_size[row];
    if (size == 0) {
        row_nnz[row] = 0;
        return;
    }

    int64_t* keys = table_keys + table_offset[row];
    scalar_t* vals = table_vals + table_offset[row];
    const int64_t mask = size - 1;
    const int shift = 1 + __clzll(size);   // 64 - log2(size)

    int64_t count = 0;

    for (int64_t ae = a_crow[row]; ae < a_crow[row + 1]; ++ae) {
        const int64_t k = a_col[ae];
        const scalar_t a_value = a_values[ae];

        for (int64_t be = b_crow[k]; be < b_crow[k + 1]; ++be) {
            const int64_t col = b_col[be];
            const scalar_t prod = a_value * b_values[be];

            int64_t slot = hash_slot(col, shift);
            while (true) {
                const int64_t key = keys[slot];
                if (key == col) {
                    vals[slot] += prod;
                    break;
                }
                if (key == -1) {
                    keys[slot] = col;
                    vals[slot] = prod;
                    ++count;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
    }

    row_nnz[row] = count;
}


template <typename scalar_t>
__global__ void compact_kernel(
    int64_t n,
    const int64_t* __restrict__ table_size,
    const int64_t* __restrict__ table_offset,
    const int64_t* __restrict__ table_keys,
    const scalar_t* __restrict__ table_vals,
    const int64_t* __restrict__ c_crow,
    int64_t* __restrict__ out_key,        // row * n + col
    scalar_t* __restrict__ out_val)
{
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n) {
        return;
    }

    const int64_t size = table_size[row];
    if (size == 0) {
        return;
    }

    const int64_t* keys = table_keys + table_offset[row];
    const scalar_t* vals = table_vals + table_offset[row];

    int64_t pos = c_crow[row];
    for (int64_t s = 0; s < size; ++s) {
        const int64_t key = keys[s];
        if (key != -1) {
            out_key[pos] = row * n + key;
            out_val[pos] = vals[s];
            ++pos;
        }
    }
}

}  // namespace
// ---- END KERNELS ----


static torch::Tensor make_csr(
    const torch::Tensor& crow,
    const torch::Tensor& col,
    const torch::Tensor& values,
    int64_t n)
{
    return torch::sparse_csr_tensor(
        crow,
        col,
        values,
        {n, n},
        torch::TensorOptions()
            .dtype(values.scalar_type())
            .device(values.device())
            .layout(torch::kSparseCsr));
}


torch::Tensor simple_spgemm_csr_cuda(
    torch::Tensor a_crow,
    torch::Tensor a_col,
    torch::Tensor a_values,

    torch::Tensor b_crow,
    torch::Tensor b_col,
    torch::Tensor b_values,

    int64_t n)
{
    TORCH_CHECK(a_crow.is_cuda(), "A crow indices must be CUDA");
    TORCH_CHECK(a_col.is_cuda(), "A col indices must be CUDA");
    TORCH_CHECK(a_values.is_cuda(), "A values must be CUDA");

    TORCH_CHECK(b_crow.is_cuda(), "B crow indices must be CUDA");
    TORCH_CHECK(b_col.is_cuda(), "B col indices must be CUDA");
    TORCH_CHECK(b_values.is_cuda(), "B values must be CUDA");

    TORCH_CHECK(a_crow.scalar_type() == torch::kInt64,
                "A crow indices must be int64");
    TORCH_CHECK(a_col.scalar_type() == torch::kInt64,
                "A col indices must be int64");
    TORCH_CHECK(b_crow.scalar_type() == torch::kInt64,
                "B crow indices must be int64");
    TORCH_CHECK(b_col.scalar_type() == torch::kInt64,
                "B col indices must be int64");

    TORCH_CHECK(a_values.scalar_type() == b_values.scalar_type(),
                "A and B value types must match");

    TORCH_CHECK(
        a_values.scalar_type() == torch::kFloat ||
        a_values.scalar_type() == torch::kDouble,
        "only float32 and float64 are supported");

    TORCH_CHECK(n > 0, "N must be positive");
    // Output entries are keyed as row * n + col in an int64.
    TORCH_CHECK(n <= 3037000499LL, "N is too large (n*n must fit in int64)");

    TORCH_CHECK(a_crow.numel() == n + 1, "invalid A CSR row pointer");
    TORCH_CHECK(b_crow.numel() == n + 1, "invalid B CSR row pointer");
    TORCH_CHECK(a_col.numel() == a_values.numel(), "invalid A CSR");
    TORCH_CHECK(b_col.numel() == b_values.numel(), "invalid B CSR");

    const auto dev = a_values.device();
    TORCH_CHECK(
        a_crow.device() == dev && a_col.device() == dev &&
        b_crow.device() == dev && b_col.device() == dev &&
        b_values.device() == dev,
        "all CSR components of A and B must be on the same GPU");

    // Make sure the launches, allocations and stream all use A's GPU.
    const c10::cuda::CUDAGuard device_guard(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const auto i64_opts = a_crow.options();             // int64, on `dev`
    const auto val_opts = a_values.options();

    const unsigned int grid =
        static_cast<unsigned int>((n + kThreads - 1) / kThreads);

    // 1. Hash-table size for every row.
    auto table_size = torch::empty({n}, i64_opts);
    table_size_kernel<<<grid, kThreads, 0, stream>>>(
        a_crow.data_ptr<int64_t>(),
        a_col.data_ptr<int64_t>(),
        b_crow.data_ptr<int64_t>(),
        n,
        table_size.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 2. Where each row's table starts in the workspace.
    auto table_end = torch::cumsum(table_size, 0);
    auto table_offset = table_end - table_size;
    const int64_t total_slots = table_end[n - 1].item<int64_t>();

    if (total_slots == 0) {
        // No products at all -> C is the all-zero matrix.
        return make_csr(
            torch::zeros({n + 1}, i64_opts),
            torch::empty({0}, i64_opts),
            torch::empty({0}, val_opts),
            n);
    }

    // 3. Accumulate every row into its hash table, count distinct columns.
    auto table_keys = torch::full({total_slots}, -1, i64_opts);
    auto table_vals = torch::empty({total_slots}, val_opts);
    auto row_nnz = torch::empty({n}, i64_opts);

    AT_DISPATCH_FLOATING_TYPES(
        a_values.scalar_type(),
        "simple_csr_spgemm_accumulate",
        [&] {
            hash_accumulate_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
                a_crow.data_ptr<int64_t>(),
                a_col.data_ptr<int64_t>(),
                a_values.data_ptr<scalar_t>(),

                b_crow.data_ptr<int64_t>(),
                b_col.data_ptr<int64_t>(),
                b_values.data_ptr<scalar_t>(),

                n,
                table_size.data_ptr<int64_t>(),
                table_offset.data_ptr<int64_t>(),
                table_keys.data_ptr<int64_t>(),
                table_vals.data_ptr<scalar_t>(),
                row_nnz.data_ptr<int64_t>());
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 4. C's row pointer: [0, cumsum(row_nnz)].
    auto c_crow = torch::zeros({n + 1}, i64_opts);
    c_crow.slice(0, 1).copy_(torch::cumsum(row_nnz, 0));
    const int64_t nnz = c_crow[n].item<int64_t>();

    // 5. Gather the occupied slots, row by row (columns still unordered).
    auto out_key = torch::empty({nnz}, i64_opts);
    auto out_val = torch::empty({nnz}, val_opts);

    AT_DISPATCH_FLOATING_TYPES(
        a_values.scalar_type(),
        "simple_csr_spgemm_compact",
        [&] {
            compact_kernel<scalar_t><<<grid, kThreads, 0, stream>>>(
                n,
                table_size.data_ptr<int64_t>(),
                table_offset.data_ptr<int64_t>(),
                table_keys.data_ptr<int64_t>(),
                table_vals.data_ptr<scalar_t>(),
                c_crow.data_ptr<int64_t>(),
                out_key.data_ptr<int64_t>(),
                out_val.data_ptr<scalar_t>());
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // 6. Sort by key = row * n + col. Rows already occupy consecutive
    //    segments in ascending order, so this only reorders inside each row.
    table_keys.reset(); table_vals.reset();
    auto sorted = torch::sort(out_key);
    auto sorted_key = std::get<0>(sorted);
    auto perm = std::get<1>(sorted);

    auto c_col = torch::remainder(sorted_key, n);
    auto c_val = out_val.index_select(0, perm);

    return make_csr(c_crow, c_col, c_val, n);
}
