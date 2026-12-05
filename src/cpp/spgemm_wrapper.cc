#include <torch/extension.h>

torch::Tensor simple_spgemm_dense_cuda(
    torch::Tensor a_crow,
    torch::Tensor a_col,
    torch::Tensor a_values,
    torch::Tensor b_crow,
    torch::Tensor b_col,
    torch::Tensor b_values,
    int64_t n);

torch::Tensor simple_spmm(
    const torch::Tensor& A,
    const torch::Tensor& B)
{
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(A.layout() == torch::kSparseCsr, "A must be CSR");
    TORCH_CHECK(B.layout() == torch::kSparseCsr, "B must be CSR");
    TORCH_CHECK(A.size(0) == A.size(1), "A must be square");
    TORCH_CHECK(B.sizes() == A.sizes(), "A and B shapes must match");

    return simple_spgemm_dense_cuda(
        A.crow_indices().contiguous(),
        A.col_indices().contiguous(),
        A.values().contiguous(),

        B.crow_indices().contiguous(),
        B.col_indices().contiguous(),
        B.values().contiguous(),

        A.size(0));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
  m.def("spmm", &simple_spmm, "simple CSR SpGEMM");
}
