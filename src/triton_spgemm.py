import triton
import torch
import triton.language as tl

@triton.jit
def symbolic_insert_kernel(
    A_rowptr, A_colind,
    B_rowptr, B_colind,
    hash_keys,
    overflow,
    M: tl.constexpr,
    HASH_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):

    row = tl.program_id(0)
    a_begin = tl.load(A_rowptr + row)
    a_end   = tl.load(A_rowptr + row + 1)
    dummy_ptr = hash_keys + M * HASH_SIZE
    row_hash_base = hash_keys + row * HASH_SIZE

    ai = a_begin + tl.arange(0, BLOCK)
    failed = tl.zeros((BLOCK,), dtype=tl.int1)
    while tl.sum((ai < a_end).to(tl.int32), axis=0) > 0:
        a_live = ai < a_end
        a_col = tl.load(A_colind + ai, mask=a_live, other=0).to(tl.int32)
        b_begin = tl.load(B_rowptr + a_col,     mask=a_live, other=0)
        b_end   = tl.load(B_rowptr + a_col + 1, mask=a_live, other=0)
        bj = b_begin
        while tl.sum((bj < b_end).to(tl.int32), axis=0) > 0:
            b_live = bj < b_end
            col = tl.load(B_colind + bj, mask=b_live, other=0).to(tl.int32)
            slot = col & (HASH_SIZE - 1)
            searching = b_live
            probes = tl.zeros((BLOCK,), dtype=tl.int32)
            while tl.sum(searching.to(tl.int32), axis=0) > 0:
                actual_ptr = row_hash_base + slot
                ptr = tl.where(searching, actual_ptr, dummy_ptr)
                empty_key = tl.full((BLOCK,), -1, tl.int32)
                old = tl.atomic_cas(ptr, empty_key, col)
                found_or_inserted = (old == -1) | (old == col)
                searching &= ~found_or_inserted
                probes += searching.to(tl.int32)
                row_full = probes >= HASH_SIZE
                failed |= searching & row_full
                searching &= ~row_full
                slot = (slot + 1) & (HASH_SIZE - 1)
            bj += 1
        ai += BLOCK

    has_failed = tl.sum(failed.to(tl.int32), axis=0) > 0
    tl.store(overflow + row, 1, mask=has_failed)



@triton.jit
def count_hash_entries_kernel(
    hash_keys,
    row_counts,
    HASH_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, HASH_SIZE)
    keys = tl.load(hash_keys + row * HASH_SIZE + offsets)
    count = tl.sum((keys != -1).to(tl.int32), axis=0)
    tl.store(row_counts + row, count)


@triton.jit
def compact_hash_to_csr_kernel(
    hash_keys,
    C_rowptr,
    C_colind,
    slot_to_cpos,
    HASH_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, HASH_SIZE)
    keys = tl.load(hash_keys + row * HASH_SIZE + slots)
    valid = keys != -1
    rank = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    c_begin = tl.load(C_rowptr + row)
    c_pos = c_begin + rank
    tl.store(C_colind + c_pos, keys, mask=valid)
    tl.store(slot_to_cpos + row * HASH_SIZE + slots, c_pos, mask=valid)


@triton.jit
def numeric_spgemm_kernel(
    A_rowptr, A_colind, A_values,
    B_rowptr, B_colind, B_values,
    hash_keys,
    slot_to_cpos,
    C_values,
    M: tl.constexpr,
    HASH_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):

    row = tl.program_id(0)
    a_begin = tl.load(A_rowptr + row)
    a_end   = tl.load(A_rowptr + row + 1)
    dummy_ptr = hash_keys + M * HASH_SIZE
    row_hash_base = hash_keys + row * HASH_SIZE
    row_slot_base = slot_to_cpos + row * HASH_SIZE
    ai = a_begin + tl.arange(0, BLOCK)
    while tl.sum((ai < a_end).to(tl.int32), axis=0) > 0:
        a_live = ai < a_end
        a_col = tl.load(A_colind + ai, mask=a_live, other=0).to(tl.int32)
        a_val = tl.load(A_values + ai, mask=a_live, other=0.0).to(tl.float32)
        b_begin = tl.load(B_rowptr + a_col,     mask=a_live, other=0)
        b_end   = tl.load(B_rowptr + a_col + 1, mask=a_live, other=0)
        bj = b_begin
        while tl.sum((bj < b_end).to(tl.int32), axis=0) > 0:
            b_live = bj < b_end
            b_col = tl.load(B_colind + bj, mask=b_live, other=0).to(tl.int32)
            b_val = tl.load(B_values + bj, mask=b_live, other=0.0).to(tl.float32)
            contribution = a_val * b_val
            slot = b_col & (HASH_SIZE - 1)
            searching = b_live
            probes = tl.zeros((BLOCK,), dtype=tl.int32)
            while tl.sum(searching.to(tl.int32), axis=0) > 0:
                actual_ptr = row_hash_base + slot
                ptr = tl.where(searching, actual_ptr, dummy_ptr)
                key = tl.load(ptr)
                hit = searching & (key == b_col)
                c_pos = tl.load(row_slot_base + slot)
                tl.atomic_add(C_values + c_pos, contribution, mask=hit)
                searching &= ~hit
                probes += searching.to(tl.int32)
                searching &= probes < HASH_SIZE
                slot = (slot + 1) & (HASH_SIZE - 1)
            bj += 1

        ai += BLOCK

def run_triton_spgemm(A, B, m, device, hash_size=2048, block=128):
    A_rowptr = A.crow_indices()
    A_colind = A.col_indices()
    A_values = A.values()
    B_rowptr = B.crow_indices()
    B_colind = B.col_indices()
    B_values = B.values()


    hash_keys = torch.full(
        (m * hash_size + 1,),
        -1,
        dtype=torch.int32,
        device=device,
    )
    hash_keys[-1] = 0  # safe inactive-lane dummy value
    overflow = torch.zeros((m,), dtype=torch.int32, device=device)
    symbolic_insert_kernel[(m,)](
        A_rowptr, A_colind,
        B_rowptr, B_colind,
        hash_keys,
        overflow,
        M=m,
        HASH_SIZE=hash_size,
        BLOCK=block,
        num_warps=4,
    )
    if overflow.any().item():
        raise RuntimeError(
            "SpGEMM symbolic hash table overflow. "
            "Increase hash_size or use a fallback for high-degree rows."
        )
    row_counts = torch.empty((m,), dtype=torch.int32, device=device)
    count_hash_entries_kernel[(m,)](
        hash_keys,
        row_counts,
        HASH_SIZE=hash_size,
        num_warps=4,
    )
    C_rowptr = torch.empty((m + 1,), dtype=torch.int32, device=device)
    C_rowptr[0] = 0
    torch.cumsum(row_counts, dim=0, out=C_rowptr[1:])
    nnzC = int(C_rowptr[-1].item())
    C_colind_capacity = torch.empty(
        (m * hash_size,), dtype=torch.int32, device=device
    )
    slot_to_cpos = torch.full(
        (m * hash_size,), -1, dtype=torch.int32, device=device
    )
    compact_hash_to_csr_kernel[(m,)](
        hash_keys,
        C_rowptr,
        C_colind_capacity,
        slot_to_cpos,
        HASH_SIZE=hash_size,
        num_warps=4,
    )
    C_values_capacity = torch.zeros(
        (m * hash_size,), dtype=torch.float32, device=device
    )
    numeric_spgemm_kernel[(m,)](
        A_rowptr, A_colind, A_values,
        B_rowptr, B_colind, B_values,
        hash_keys,
        slot_to_cpos,
        C_values_capacity,
        M=m,
        HASH_SIZE=hash_size,
        BLOCK=block,
        num_warps=4,
    )

    return (
        C_rowptr,
        C_colind_capacity[:nnzC],
        C_values_capacity[:nnzC],
    )
