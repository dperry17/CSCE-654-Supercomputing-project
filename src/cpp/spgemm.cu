#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>


// B's CSR columns must be sorted within each row.
__device__ __forceinline__
int64_t binary_search_csr_row(
    const int64_t* __restrict__ col_indices,
    int64_t begin,
    int64_t end,
    int64_t target_col)
{
    const int64_t row_end = end;
    while (begin < end) {
        const int64_t mid = begin + ((end - begin) >> 1);
        const int64_t value = col_indices[mid];
        if (value < target_col) {
            begin = mid + 1;
        } else {
            end = mid;
        }
    }

    if (begin < row_end && col_indices[begin] == target_col) {
        return begin;
    }

    return -1;
}


/*
 * Simple CSR x CSR -> dense matrix kernel.
 *
 * Each thread calculates exactly one C[row, col].
 *
 * A: CSR N x N
 * B: CSR N x N
 * C: dense N x N, row-major
 */
template <typename scalar_t>
__global__ void csr_spgemm_dense_kernel(
    const int64_t* __restrict__ a_crow,
    const int64_t* __restrict__ a_col,
    const scalar_t* __restrict__ a_values,

    const int64_t* __restrict__ b_crow,
    const int64_t* __restrict__ b_col,
    const scalar_t* __restrict__ b_values,

    int64_t n,
    scalar_t* __restrict__ c_dense)
{
    const int64_t linear_index =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    const int64_t total_elements = n * n;

    if (linear_index >= total_elements) {
        return;
    }

    const int64_t row = linear_index / n;
    const int64_t col = linear_index % n;

    scalar_t sum = scalar_t(0);

    // Iterate A[row, k].
    const int64_t a_begin = a_crow[row];
    const int64_t a_end = a_crow[row + 1];

    for (int64_t ae = a_begin; ae < a_end; ++ae) {
        const int64_t k = a_col[ae];
        const scalar_t a_value = a_values[ae];

        // Search B[k, col].
        const int64_t b_begin = b_crow[k];
        const int64_t b_end = b_crow[k + 1];

        const int64_t be = binary_search_csr_row(
            b_col,
            b_begin,
            b_end,
            col);

        if (be >= 0) {
            sum += a_value * b_values[be];
        }
    }

    c_dense[linear_index] = sum;
}


torch::Tensor simple_spgemm_dense_cuda(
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
    TORCH_CHECK(a_crow.numel() == n + 1, "invalid A CSR row pointer");
    TORCH_CHECK(b_crow.numel() == n + 1, "invalid B CSR row pointer");
    TORCH_CHECK(a_col.numel() == a_values.numel(), "invalid A CSR");
    TORCH_CHECK(b_col.numel() == b_values.numel(), "invalid B CSR");

    TORCH_CHECK(
        a_values.device() == b_values.device(),
        "A and B must be on the same GPU");

    // This allocates N*N entries: only suitable for small matrices.
    auto c_dense = torch::empty(
        {n, n},
        a_values.options());

    constexpr int threads = 256;
    const int64_t total = n * n;
    const int64_t blocks = (total + threads - 1) / threads;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    AT_DISPATCH_FLOATING_TYPES(
        a_values.scalar_type(),
        "simple_csr_spgemm_dense",
        [&] {
            csr_spgemm_dense_kernel<scalar_t><<<
                blocks,
                threads,
                0,
                stream>>>(
                a_crow.data_ptr<int64_t>(),
                a_col.data_ptr<int64_t>(),
                a_values.data_ptr<scalar_t>(),

                b_crow.data_ptr<int64_t>(),
                b_col.data_ptr<int64_t>(),
                b_values.data_ptr<scalar_t>(),

                n,
                c_dense.data_ptr<scalar_t>());
        });

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return c_dense;
}
