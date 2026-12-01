"""CGLS для задачи min ||A x - b||_2 с Декартовой декомпозицией."""
from pathlib import Path
import argparse
import math
import time

import numpy as np
from mpi4py import MPI


def split_counts(length, parts):
    q, r = divmod(int(length), int(parts))
    counts = np.full(parts, q, dtype=np.int32)
    counts[:r] += 1
    displs = np.zeros(parts, dtype=np.int32)
    if parts > 1:
        displs[1:] = np.cumsum(counts[:-1])
    return counts, displs


def ring_sum(comm_line, local):
    """
    На каждом шаге текущий пакет пересылается следующему процессу,
    принимается от предыдущего и добавляется к локальному аккумулятору.
    После size-1 шагов у каждого участника находится полная сумма.
    """
    total = np.ascontiguousarray(local, dtype=np.float64).copy()
    circulating = total.copy()
    if comm_line.Get_size() == 1:
        return total

    source, dest = comm_line.Shift(0, 1)
    for step in range(comm_line.Get_size() - 1):
        comm_line.Sendrecv_replace(
            circulating, dest=dest, sendtag=100 + step,
            source=source, recvtag=100 + step
        )
        total += circulating
    return total


def ring_sum_scalar(comm_line, value):
    buf = np.array([float(value)], dtype=np.float64)
    return float(ring_sum(comm_line, buf)[0])


def read_input(root_dir):
    vals = np.loadtxt("data/in.dat", dtype=np.int64).reshape(-1)
    if vals.size < 2:
        raise ValueError("data/in.dat должен содержать N и M (по одному числу в строке)")
    n, m = int(vals[0]), int(vals[1])
    if n <= 0 or m <= 0:
        raise ValueError(f"Некорректные размеры: N={n}, M={m}")

    a = np.loadtxt("data/AData.dat", dtype=np.float64).reshape(-1)
    if a.size != m * n:
        raise ValueError(f"AData.dat: ожидалось {m*n} значений, получено {a.size}")
    a = np.ascontiguousarray(a.reshape(m, n))

    b = np.loadtxt("data/bData.dat", dtype=np.float64).reshape(-1)
    if b.size != m:
        raise ValueError(f"bData.dat: ожидалось {m} значений, получено {b.size}")
    return m, n, a, np.ascontiguousarray(b)


def scatter_matrix_2d(comm_cart, A_root, M, N, row, col, q):
    m_counts, m_displs = split_counts(M, q)
    n_counts, n_displs = split_counts(N, q)
    m_local = int(m_counts[row])
    n_local = int(n_counts[col])

    size = comm_cart.Get_size()
    sendcounts = np.zeros(size, dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    packed_blocks = []
    offset = 0

    if comm_cart.Get_rank() == 0:
        for cart_rank in range(size):
            rr, cc = comm_cart.Get_coords(cart_rank)
            block = np.ascontiguousarray(
                A_root[
                    m_displs[rr]:m_displs[rr] + m_counts[rr],
                    n_displs[cc]:n_displs[cc] + n_counts[cc],
                ]
            ).ravel()
            packed_blocks.append(block)
            sendcounts[cart_rank] = block.size
            displs[cart_rank] = offset
            offset += block.size
        packed = np.concatenate(packed_blocks) if packed_blocks else np.empty(0)
    else:
        packed = None

    local = np.empty(m_local * n_local, dtype=np.float64)
    comm_cart.Scatterv(
        [packed, sendcounts, displs, MPI.DOUBLE] if comm_cart.Get_rank() == 0 else None,
        [local, local.size, MPI.DOUBLE],
        root=0,
    )
    return local.reshape(m_local, n_local), m_counts, m_displs, n_counts, n_displs


def scatter_b_first_column(comm_cart, comm_row, b_root, M, m_counts, m_displs, row, col, q):
    size = comm_cart.Get_size()
    sendcounts = np.zeros(size, dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    chunks = []
    offset = 0
    if comm_cart.Get_rank() == 0:
        for cart_rank in range(size):
            rr, cc = comm_cart.Get_coords(cart_rank)
            chunk = np.ascontiguousarray(
                b_root[m_displs[rr]:m_displs[rr] + m_counts[rr]]
            ) if cc == 0 else np.empty(0, dtype=np.float64)
            chunks.append(chunk)
            sendcounts[cart_rank] = chunk.size
            displs[cart_rank] = offset
            offset += chunk.size
        packed = np.concatenate(chunks) if chunks else np.empty(0)
    else:
        packed = None

    received = np.empty(int(m_counts[row]) if col == 0 else 0, dtype=np.float64)
    comm_cart.Scatterv(
        [packed, sendcounts, displs, MPI.DOUBLE] if comm_cart.Get_rank() == 0 else None,
        [received, received.size, MPI.DOUBLE],
        root=0,
    )
    b_part = np.empty(int(m_counts[row]), dtype=np.float64)
    if col == 0:
        b_part[:] = received
    comm_row.Bcast(b_part, root=0)
    return b_part


def scatter_x_first_row(comm_cart, comm_col, x_root, N, n_counts, n_displs, row, col, q):
    size = comm_cart.Get_size()
    sendcounts = np.zeros(size, dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    chunks = []
    offset = 0
    if comm_cart.Get_rank() == 0:
        for cart_rank in range(size):
            rr, cc = comm_cart.Get_coords(cart_rank)
            chunk = np.ascontiguousarray(
                x_root[n_displs[cc]:n_displs[cc] + n_counts[cc]]
            ) if rr == 0 else np.empty(0, dtype=np.float64)
            chunks.append(chunk)
            sendcounts[cart_rank] = chunk.size
            displs[cart_rank] = offset
            offset += chunk.size
        packed = np.concatenate(chunks) if chunks else np.empty(0)
    else:
        packed = None

    received = np.empty(int(n_counts[col]) if row == 0 else 0, dtype=np.float64)
    comm_cart.Scatterv(
        [packed, sendcounts, displs, MPI.DOUBLE] if comm_cart.Get_rank() == 0 else None,
        [received, received.size, MPI.DOUBLE],
        root=0,
    )
    x_part = np.empty(int(n_counts[col]), dtype=np.float64)
    if row == 0:
        x_part[:] = received
    comm_col.Bcast(x_part, root=0)
    return x_part


def dot_on_first_row(a_part, b_part, comm_row, row):
    if row != 0:
        return None
    local = float(np.dot(a_part, b_part))
    return ring_sum_scalar(comm_row, local)


def conjugate_gradient_method(
    A_part, b_part, x_part, comm_row, comm_col, row, col,
    max_iter, tol=1e-10
):
    """Корректный CGLS: alpha=gamma/(Ap,Ap), beta=gamma_new/gamma."""
    if row == 0:
        x = x_part.copy()
        r = A_part.T @ b_part
        p = r.copy()
        gamma = dot_on_first_row(r, r, comm_row, row)
        rhs_norm = math.sqrt(max(gamma, 0.0))
        threshold = tol * max(1.0, rhs_norm)
    else:
        x = r = p = None
        gamma = rhs_norm = threshold = None

    iterations = 0
    for k in range(max_iter):
        flag = np.ones(1, dtype=np.int32)
        if row == 0 and math.sqrt(max(gamma, 0.0)) <= threshold:
            flag[0] = 0
        comm_col.Bcast(flag, root=0)
        if flag[0] == 0:
            break

        p_for_all = p.copy() if row == 0 else np.empty(A_part.shape[1], dtype=np.float64)
        comm_col.Bcast(p_for_all, root=0)

        # Ap: локальные произведения суммируются по строке процессной сетки.
        Ap_local = A_part @ p_for_all
        Ap_part = ring_sum(comm_row, Ap_local)

        # A^T Ap: частичные вклады суммируются по столбцу сетки.
        q_local = A_part.T @ Ap_part
        q_part = ring_sum(comm_col, q_local)

        if row == 0:
            delta = dot_on_first_row(Ap_part, Ap_part, comm_row, row)
            if not np.isfinite(delta) or delta <= np.finfo(float).tiny:
                flag[0] = 0
            else:
                alpha = gamma / delta
                x += alpha * p
                r -= alpha * q_part
                gamma_new = dot_on_first_row(r, r, comm_row, row)
                if gamma <= np.finfo(float).tiny:
                    flag[0] = 0
                else:
                    beta = gamma_new / gamma
                    p = r + beta * p
                    gamma = gamma_new
        comm_col.Bcast(flag, root=0)
        iterations = k + 1
        if flag[0] == 0:
            break

    return x, iterations, (math.sqrt(max(gamma, 0.0)) if row == 0 else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--data-dir", default="data")
    args = parser.parse_args()

    world = MPI.COMM_WORLD
    world_rank = world.Get_rank()
    size = world.Get_size()
    q = math.isqrt(size)
    if q * q != size:
        if world_rank == 0:
            print(f"Ошибка: требуется квадратное число процессов, получено {size}.")
        world.Abort(1)

    comm_cart = world.Create_cart(dims=(q, q), periods=(True, True), reorder=True)
    cart_rank = comm_cart.Get_rank()
    row, col = comm_cart.Get_coords(cart_rank)
    neighbour_up, neighbour_down = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)

    # Подкоммуникаторы получены средствами Cartesian topology, а не Split.
    comm_row = comm_cart.Sub((False, True))
    comm_col = comm_cart.Sub((True, False))

    if cart_rank == 0:
        M, N, A_root, b_root = read_input(Path(args.data_dir).resolve())
        dims_buf = np.array([M, N], dtype=np.int32)
    else:
        A_root = b_root = None
        dims_buf = np.zeros(2, dtype=np.int32)
    comm_cart.Bcast(dims_buf, root=0)
    M, N = map(int, dims_buf)

    A_part, m_counts, m_displs, n_counts, n_displs = scatter_matrix_2d(
        comm_cart, A_root, M, N, row, col, q
    )
    b_part = scatter_b_first_column(
        comm_cart, comm_row, b_root, M, m_counts, m_displs, row, col, q
    )

    # Для задачи наименьших квадратов начальное приближение x=0.
    x0_part = np.zeros(int(n_counts[col]), dtype=np.float64)

    comm_cart.Barrier()
    t0 = MPI.Wtime()
    x_result, iterations, grad_norm = conjugate_gradient_method(
        A_part, b_part, x0_part, comm_row, comm_col, row, col,
        max_iter=args.max_iter or max(100, 10 * N), tol=args.tol
    )
    local_elapsed = MPI.Wtime() - t0
    elapsed_values = comm_cart.gather(local_elapsed, root=0)

    if row == 0:
        if cart_rank == 0:
            x_full = np.empty(N, dtype=np.float64)
            recv_spec = [x_full, n_counts, n_displs, MPI.DOUBLE]
        else:
            x_full = None
            recv_spec = None
        comm_row.Gatherv(
            [x_result, int(n_counts[col]), MPI.DOUBLE],
            recv_spec,
            root=0,
        )
    else:
        x_full = None

    if cart_rank == 0:
        out_dir = Path("results")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savetxt(out_dir / "x_cart.dat", x_full, fmt="%.16e")
        elapsed = max(elapsed_values)
        residual = np.linalg.norm(A_root @ x_full - b_root)
        print(f"M={M} N={N} processes={size} grid={q}x{q}")
        print(f"iterations={iterations}")
        print(f"gradient_norm={grad_norm}")
        print(f"residual_norm={residual}")
        print(f"CG_SECONDS={elapsed}")
        print(f"Решение сохранено в results/x_cart.dat")

    comm_row.Free()
    comm_col.Free()
    comm_cart.Free()


if __name__ == "__main__":
    main()
