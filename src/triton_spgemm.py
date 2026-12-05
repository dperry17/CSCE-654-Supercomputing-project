import torch
import triton
import triton.language as tl

# Design (same 4-phase structure as before, but cost now scales with real work):
#   0. host: per-row upper bound  ub[i] = sum_k nnz(B[k,:]) for k in A[i,:]
#            -> per-row hash table of size nextpow2(2*min(ub, ncols)), packed back to back
#   1. symbolic: insert every product column into the row's table (CAS)
#   2. count + prefix sum -> exact nnz(C), allocate C with exactly nnzC entries
#   3. numeric: probe the table, atomic_add into a value table that parallels the key table
#   4. compact: table -> CSR rows
#
# Kernel layout: one program per row. A's nonzeros are walked with a scalar loop and the
# lanes run along the *contiguous* B row, so B loads are coalesced and lanes are busy.


@triton.jit
def symbolic_insert_kernel(
    A_rowptr, A_colind,
    B_rowptr, B_colind,
    row_order, hash_off, hash_sz,
    hash_keys, dummy_base,
    BLOCK: tl.constexpr,
):
    row = tl.load(row_order + tl.program_id(0))
    a_begin = tl.load(A_rowptr + row).to(tl.int32)
    a_end = tl.load(A_rowptr + row + 1).to(tl.int32)
    kbase = hash_keys + tl.load(hash_off + row)
    hmask = tl.load(hash_sz + row) - 1

    lane = tl.arange(0, BLOCK)
    # one private dummy slot per lane (initialised to 0, so CAS(-1 -> col) never fires);
    # avoids every masked lane hammering the same address
    dummy = hash_keys + dummy_base + lane
    empty = tl.full((BLOCK,), -1, tl.int32)

    for ai in range(a_begin, a_end):
        k = tl.load(A_colind + ai)
        b_begin = tl.load(B_rowptr + k).to(tl.int32)
        b_end = tl.load(B_rowptr + k + 1).to(tl.int32)
        for bj in range(b_begin, b_end, BLOCK):
            offs = bj + lane
            live = offs < b_end
            col = tl.load(B_colind + offs, mask=live, other=0).to(tl.int32)
            slot = (col * 107) & hmask
            searching = live
            # table is >= 2x the max possible distinct keys, so this always terminates
            while tl.sum(searching.to(tl.int32), axis=0) > 0:
                ptr = tl.where(searching, kbase + slot, dummy)
                old = tl.atomic_cas(ptr, empty, col)
                searching = searching & (old != -1) & (old != col)
                slot = (slot + 1) & hmask


@triton.jit
def count_hash_entries_kernel(
    hash_keys, row_order, hash_off, hash_sz, row_counts,
    SCAN: tl.constexpr,
):
    row = tl.load(row_order + tl.program_id(0))
    kbase = hash_keys + tl.load(hash_off + row)
    size = tl.load(hash_sz + row)
    lane = tl.arange(0, SCAN)
    acc = tl.zeros((SCAN,), tl.int32)
    for start in range(0, size, SCAN):
        offs = start + lane
        keys = tl.load(kbase + offs, mask=offs < size, other=-1)
        acc += (keys != -1).to(tl.int32)
    tl.store(row_counts + row, tl.sum(acc, axis=0))


@triton.jit
def numeric_spgemm_kernel(
    A_rowptr, A_colind, A_values,
    B_rowptr, B_colind, B_values,
    row_order, hash_off, hash_sz,
    hash_keys, hash_vals,
    BLOCK: tl.constexpr,
):
    row = tl.load(row_order + tl.program_id(0))
    a_begin = tl.load(A_rowptr + row).to(tl.int32)
    a_end = tl.load(A_rowptr + row + 1).to(tl.int32)
    off = tl.load(hash_off + row)
    kbase = hash_keys + off
    vbase = hash_vals + off
    hmask = tl.load(hash_sz + row) - 1
    lane = tl.arange(0, BLOCK)

    for ai in range(a_begin, a_end):
        k = tl.load(A_colind + ai)
        a_val = tl.load(A_values + ai).to(tl.float32)
        b_begin = tl.load(B_rowptr + k).to(tl.int32)
        b_end = tl.load(B_rowptr + k + 1).to(tl.int32)
        for bj in range(b_begin, b_end, BLOCK):
            offs = bj + lane
            live = offs < b_end
            col = tl.load(B_colind + offs, mask=live, other=0).to(tl.int32)
            val = tl.load(B_values + offs, mask=live, other=0.0).to(tl.float32) * a_val
            slot = (col * 107) & hmask
            searching = live
            while tl.sum(searching.to(tl.int32), axis=0) > 0:
                key = tl.load(kbase + slot, mask=searching, other=-1)
                hit = searching & (key == col)
                tl.atomic_add(vbase + slot, val, mask=hit)
                searching = searching & ~hit
                slot = (slot + 1) & hmask


@triton.jit
def compact_hash_to_csr_kernel(
    hash_keys, hash_vals, row_order, hash_off, hash_sz,
    C_rowptr, C_colind, C_values,
    SCAN: tl.constexpr,
):
    row = tl.load(row_order + tl.program_id(0))
    off = tl.load(hash_off + row)
    kbase = hash_keys + off
    vbase = hash_vals + off
    size = tl.load(hash_sz + row)
    out = tl.load(C_rowptr + row)  # int32 scalar, carried across chunks
    lane = tl.arange(0, SCAN)
    for start in range(0, size, SCAN):
        offs = start + lane
        live = offs < size
        keys = tl.load(kbase + offs, mask=live, other=-1)
        vals = tl.load(vbase + offs, mask=live, other=0.0)
        valid = keys != -1
        v = valid.to(tl.int32)
        pos = out + tl.cumsum(v, axis=0) - 1
        tl.store(C_colind + pos, keys, mask=valid)
        tl.store(C_values + pos, vals, mask=valid)
        out += tl.sum(v, axis=0)


def run_triton_spgemm(A, B, m, device, block=32, num_warps=1, scan=512):
    A_rowptr, A_colind, A_values = A.crow_indices(), A.col_indices(), A.values()
    B_rowptr, B_colind, B_values = B.crow_indices(), B.col_indices(), B.values()
    n = B.size(1)

    # ---- phase 0: per-row work bound and table sizing (all on GPU, no per-row python) ----
    b_len = (B_rowptr[1:] - B_rowptr[:-1]).long()
    prod = b_len[A_colind.long()]                      # products generated by each A nonzero
    csum = torch.zeros(prod.numel() + 1, dtype=torch.int64, device=device)
    torch.cumsum(prod, 0, out=csum[1:])
    ub = csum[A_rowptr[1:].long()] - csum[A_rowptr[:-1].long()]
    ub = ub.clamp(max=n)                               # a row of C can't have > n entries
    need = (2 * ub).clamp(min=16)                      # load factor <= 0.5
    e = torch.ceil(torch.log2(need.double())).long()
    hash_sz64 = torch.ones_like(e) << e                # next power of two
    hash_off = torch.cumsum(hash_sz64, 0) - hash_sz64  # exclusive prefix sum
    hash_sz = hash_sz64.to(torch.int32)
    total = int(hash_sz64.sum().item())
    # heaviest rows first -> better load balance (no long tail of big rows)
    row_order = torch.argsort(ub, descending=True)

    hash_keys = torch.full((total + block,), -1, dtype=torch.int32, device=device)
    hash_keys[total:] = 0                              # per-lane dummy slots, see kernel

    # ---- phase 1: symbolic ----
    symbolic_insert_kernel[(m,)](
        A_rowptr, A_colind, B_rowptr, B_colind,
        row_order, hash_off, hash_sz,
        hash_keys, total,
        BLOCK=block, num_warps=num_warps,
    )

    # ---- phase 2: counts -> exact output size ----
    row_counts = torch.empty((m,), dtype=torch.int32, device=device)
    count_hash_entries_kernel[(m,)](
        hash_keys, row_order, hash_off, hash_sz, row_counts,
        SCAN=scan, num_warps=4,
    )
    C_rowptr = torch.zeros((m + 1,), dtype=torch.int32, device=device)
    C_rowptr[1:] = torch.cumsum(row_counts, 0)
    nnzC = int(C_rowptr[-1].item())
    C_colind = torch.empty((nnzC,), dtype=torch.int32, device=device)
    C_values = torch.empty((nnzC,), dtype=torch.float32, device=device)

    # ---- phase 3: numeric ----
    hash_vals = torch.zeros((total,), dtype=torch.float32, device=device)
    numeric_spgemm_kernel[(m,)](
        A_rowptr, A_colind, A_values,
        B_rowptr, B_colind, B_values,
        row_order, hash_off, hash_sz,
        hash_keys, hash_vals,
        BLOCK=block, num_warps=num_warps,
    )

    # ---- phase 4: compact ----
    compact_hash_to_csr_kernel[(m,)](
        hash_keys, hash_vals, row_order, hash_off, hash_sz,
        C_rowptr, C_colind, C_values,
        SCAN=scan, num_warps=4,
    )
    return C_rowptr, C_colind, C_values


if __name__ == "__main__":
    # correctness check against scipy (no dense conversion, safe for big matrices)
    import numpy as np
    import scipy.sparse as sps

    dev = torch.device("cuda:0")
    S = sps.random(20000, 20000, density=3e-4, format="csr", dtype=np.float32, random_state=0)
    S.sum_duplicates()
    S.sort_indices()
    T = torch.sparse_csr_tensor(
        torch.from_numpy(S.indptr.astype(np.int64)),
        torch.from_numpy(S.indices.astype(np.int64)),
        torch.from_numpy(S.data),
        size=S.shape, device=dev,
    )
    rp, ci, va = run_triton_spgemm(T, T.clone(), S.shape[0], dev)
    C = sps.csr_matrix((va.cpu().numpy(), ci.cpu().numpy(), rp.cpu().numpy()), shape=S.shape)
    ref = S @ S
    print("nnz triton/ref:", C.nnz, ref.nnz)
    print("max abs diff:", abs(C - ref).max())
