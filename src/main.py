import argparse
import scipy as sp
import torch
from triton_spgemm import run_triton_spgemm
import numpy as np
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
import pandas as pd
import torch.utils.benchmark as benchmark
from torch.utils.flop_counter import FlopCounterMode
import pynvml

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)

extension_dir = (
    HERE
    / "cpp"
    / "build"
    / "lib.linux-x86_64-cpython-314"
)
sys.path.insert(0, str(extension_dir))
import tilespgemm_cuda

def spgemm_flops(A, B):
    nnz_prow = np.diff(B.indptr)
    return 2 * int(nnz_prow[A.indices].sum())


def main(args):
    version = args.v
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(torch.cuda.get_device_name(0))
    print("Loaded extension:", tilespgemm_cuda.__file__)
    print("CUDA count:", torch.cuda.device_count())
    print("Current CUDA device:", torch.cuda.current_device())
    matrix = sp.io.mmread(args.A).tocsr()
    flops = spgemm_flops(matrix, matrix)
    matrix.sum_duplicates()
    matrix.sort_indices()
    A = matrix
    A = torch.sparse_csr_tensor(
        torch.from_numpy(A.indptr.astype(np.int64, copy=False)),
        torch.from_numpy(A.indices.astype(np.int64, copy=False)),
        torch.from_numpy(A.data.astype(np.float32, copy=False)),
        size=A.shape,
        device=device,
    )
    B = A.clone()
    m = A.size(0)
    ms = 0
    p='results.csv'
    joules = 0
    peak_mem = 0
    if version == 'triton':
        run_triton_spgemm(A, B, m, device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        s.record()
        rowptr, colind, values = run_triton_spgemm(A, B, m, device)
        e.record()
        torch.cuda.synchronize()
        peak_mem = torch.cuda.memory_allocated() - base
        joules = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0)/ 1e3
        ms = s.elapsed_time(e)
        C = torch.sparse_csr_tensor(rowptr, colind, values, size=(A.size(0), B.size(1)), device=A.device).to_dense()
        print(C)
    elif version == 'cusparse':
        torch.sparse.mm(A, B)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        s.record()
        C = torch.sparse.mm(A, B)
        e.record()
        torch.cuda.synchronize()
        peak_mem = torch.cuda.memory_allocated() - base
        joules = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0)/ 1e3
        ms = s.elapsed_time(e)
        print(C)
    elif version == 'cuda':
        tilespgemm_cuda.spmm(A, B)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
        s.record()
        C = tilespgemm_cuda.spmm(A, B)
        e.record()
        torch.cuda.synchronize()
        peak_mem = torch.cuda.memory_allocated() - base
        joules = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0)/ 1e3
        ms = s.elapsed_time(e)
        print(C)
    FLOPs = flops / ms
    df = pd.DataFrame([{"version": args.v, "Matrix": args.A, "time(ms)": ms
                        ,"flops": FLOPs, "Joules": joules, "Peak memory(MiB)": peak_mem}])
    df.to_csv(p, mode='a')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="arguments to benchmark spgemm")
    parser.add_argument("-A", type=str, help="path to matrix market file")
    parser.add_argument("-v", type=str, help="which version to run")
    args = parser.parse_args()
    main(args)
