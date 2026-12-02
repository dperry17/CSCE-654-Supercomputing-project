import argparse
import scipy as sp
import torch

from triton_spgemm import run_triton_spgemm
import numpy as np

def main(args):
    version = args.v
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matrix = sp.io.mmread(args.A)
    A = matrix.tocsr()
    A = torch.sparse_csr_tensor(
        torch.from_numpy(A.indptr.astype(np.int32, copy=False)),
        torch.from_numpy(A.indices.astype(np.int32, copy=False)),
        torch.from_numpy(A.data.astype(np.float32, copy=False)),
        size=A.shape,
        device=device,
    )
    B = A.clone()
    m = A.size(0)
    if version == 'triton':
        rowptr, colind, values = run_triton_spgemm(A, B, m, device)
        C = torch.sparse_csr_tensor(rowptr, colind, values, size=(A.size(0), B.size(1)), device=A.device).to_dense()
        print(C)
    elif version == 'cusparse':
        C = torch.sparse.mm(A, B).to_dense()
        print(C)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="arguments to benchmark spgemm")
    parser.add_argument("-A", type=str, help="path to matrix market file")
    parser.add_argument("-v", type=str, help="which version to run")
    args = parser.parse_args()
    main(args)
