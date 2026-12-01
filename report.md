# Отчет по лабораторной работе №6
# Виртуальные топологии в MPI. Оптимизация коммуникаций

## Сведения о студенте
**Дата:** [2004-10-28]
**Семестр:** 9
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Горчаков Роман Владимирович

## Сведения о процессоре
**Название:** 11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz (2.50 GHz)
**Количество ядер и потоков:** 4 ядра и 8 потоков
**ОЗУ:** 16.0 Гигабайт

## Цель работы
Освоить технику создания и использования виртуальных топологий в MPI.
Изучить функции `Create_cart`, `Shift` и `Sendrecv_replace` для оптимизации коммуникационных операций в параллельных алгоритмах.
Применить декартову топологию типа "тор" для оптимизации метода сопряжённых градиентов.

## Теоретическая часть
- **Виртуальные топологии:** Программно реализуемые схемы, которые задают логические связи между процессами (или виртуальными машинами) в параллельных вычислительных системах.
- **Декартовы топологии:** Способ организации процессов в параллельных вычислениях, при котором они представляются в виде прямоугольной решётки произвольной размерности, а для адресации каждого процесса используется декартова система координат. 
- **Функции MPI:** `Create_cart`, `Get_rank`, `Shift`, `Sendrecv_replace`
- **Оптимизация коммуникаций:** Замена коллективных операций на топологически-ориентированные обмены

## Практическая часть

### Задача 1: Базовые операции с декартовой топологией
**Цель:** Реализовать программу, создающую двумерную декартову топологию типа "тор"

**Код:**
topology.py

```python
"""Проверка двумерной декартовой топологии- тора и кольцевого обмена."""
from mpi4py import MPI
import math
import numpy as np


def main():
    world = MPI.COMM_WORLD
    size = world.Get_size()
    rank = world.Get_rank()

    side = math.isqrt(size)
    if side * side != size:
        if rank == 0:
            print(f"Ошибка: число процессов {size} должно быть полным квадратом (1, 4, 9, 16, ...).")
        world.Abort(1)

    dims = (side, side)
    periods = (True, True)
    comm_cart = world.Create_cart(dims=dims, periods=periods, reorder=True)

    cart_rank = comm_cart.Get_rank()
    coords = comm_cart.Get_coords(cart_rank)

    # Shift возвращает (источник, назначение): отрицательное и положительное
    # направления вдоль выбранной координаты.
    neighbour_up, neighbour_down = comm_cart.Shift(0, 1)
    neighbour_left, neighbour_right = comm_cart.Shift(1, 1)

    print(
        f"world_rank={rank:2d} cart_rank={cart_rank:2d} coords={coords} | "
        f"up={neighbour_up}, down={neighbour_down}, "
        f"left={neighbour_left}, right={neighbour_right}",
        flush=True,
    )

    # Уникальное значение каждого процесса. Передвигаем буфер вправо по
    # горизонтальному кольцу и накапливаем полученные значения.
    value = np.array([float(cart_rank + 1)], dtype=np.float64)
    accumulated = value.copy()
    row_comm = comm_cart.Sub((False, True))
    source, dest = row_comm.Shift(0, 1)
    circulating = value.copy()

    for _ in range(row_comm.Get_size() - 1):
        row_comm.Sendrecv_replace(
            circulating, dest=dest, sendtag=71,
            source=source, recvtag=71
        )
        accumulated += circulating

    expected = side * (side + 1) / 2.0
    # При reorder cart ranks в строке могут быть не последовательными
    # world ranks, но cart ranks в строке от 0 до side-1.
    row_expected = sum(
        float(comm_cart.Get_cart_rank((coords[0], c)) + 1)
        for c in range(side)
    )
    assert np.isclose(accumulated[0], row_expected), (
        f"rank {cart_rank}: получено {accumulated[0]}, ожидалось {row_expected}"
    )

    print(
        f"cart_rank={cart_rank} row_sum={accumulated[0]:.1f} "
        f"(проверка пройдена)",
        flush=True,
    )

    row_comm.Free()
    comm_cart.Free()


if __name__ == "__main__":
    main()
```

gradients_cart.py

```python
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
```

benchmark.py

```python
"""Повторные замеры Cartesian-CGLS и построение графиков."""
import argparse
import csv
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "src" / "gradients_cart.py"


def read_dimensions():
    vals = np.loadtxt(ROOT / "data" / "in.dat", dtype=np.int64).reshape(-1)
    if vals.size < 2:
        raise ValueError("in.dat должен содержать N и M")
    return int(vals[1]), int(vals[0])


def run_once(mpiexec, nproc):
    cmd = [mpiexec, "-n", str(nproc), sys.executable, str(SCRIPT)]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(
            f"Запуск завершился с кодом {p.returncode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    match = re.search(r"CG_SECONDS=([0-9.eE+-]+)", p.stdout)
    if not match:
        raise RuntimeError(f"Не найден маркер CG_SECONDS в выводе:\n{p.stdout}")
    return float(match.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processes", nargs="+", type=int, default=[4, 9, 16])
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--mpiexec", default="mpiexec")
    ap.add_argument("--label", default="dataset_A")
    args = ap.parse_args()

    if args.repeats < 1:
        ap.error("--repeats должен быть не меньше 1")
    counts = sorted(set([1] + args.processes))
    for p in counts:
        if math.isqrt(p) ** 2 != p:
            ap.error(f"{p} не является полным квадратом")

    M, N = read_dimensions()
    (ROOT / "results").mkdir(exist_ok=True)
    rows = []
    for p in counts:
        samples = []
        for i in range(args.repeats):
            value = run_once(args.mpiexec, p)
            samples.append(value)
            print(f"{args.label}: processes={p}, run={i+1}/{args.repeats}, time={value:.6f}s")
        rows.append({
            "dataset": args.label, "M": M, "N": N, "processes": p,
            "runs": args.repeats,
            "mean_seconds": statistics.mean(samples),
            "stdev_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        })

    t1 = next(r["mean_seconds"] for r in rows if r["processes"] == 1)
    for r in rows:
        r["speedup"] = t1 / r["mean_seconds"]
        r["efficiency"] = r["speedup"] / r["processes"]

    csv_path = ROOT / "results" / "cartesian_timings.csv"
    fields = ["dataset", "M", "N", "processes", "runs",
              "mean_seconds", "stdev_seconds", "speedup", "efficiency"]
    old = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
        old = [r for r in old if r["dataset"] != args.label]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(old + rows)

    labels = sorted({r["dataset"] for r in old + rows})
    all_rows = old + rows
    for field, ylabel, filename in [
        ("mean_seconds", "Время выполнения, с", "execution_time.png"),
        ("speedup", "Ускорение", "speedup.png"),
        ("efficiency", "Эффективность", "efficiency.png"),
    ]:
        plt.figure(figsize=(8, 5))
        for label in labels:
            subset = sorted(
                [r for r in all_rows if r["dataset"] == label],
                key=lambda x: int(x["processes"])
            )
            plt.plot(
                [int(r["processes"]) for r in subset],
                [float(r[field]) for r in subset],
                marker="o", label=label
            )
        plt.xlabel("Количество MPI-процессов")
        plt.ylabel(ylabel)
        plt.xticks(sorted({int(r["processes"]) for r in all_rows}))
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(ROOT / "results" / filename, dpi=160)
        plt.close()

    print("Графики сохранены в папке results.")


if __name__ == "__main__":
    main()
```

**Проверка:**
```bash
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 4 python src/gradients_cart.py
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 9 python src/gradients_cart.py
& "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe" -n 16 python src/gradients_cart.py
python src/benchmark.py --processes 4 9 16 --repeats 5 --label A --mpiexec "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe"
python src/compare_legacy.py --name lab3 --script "C:\Users\Admin\Desktop\СКФУ\Магистратура\Параллельные вычисления\labs\3\src\3_1.py" --processes 4 9 16 --repeats 5 --mpiexec "C:\Users\Admin\AppData\Local\Programs\Python\Python312\Library\bin\mpiexec.exe"
```

**Результаты:**
M=200000 N=200
processes=4 grid=2x2
iterations=1
gradient_norm=1.8738149555567407e-07
residual_norm=170.92386413707598
CG_SECONDS=0.07878559999880963
processes=9 grid=3x3
iterations=2
gradient_norm=1.3340996549197585e-05
residual_norm=197.33166488164974
CG_SECONDS=0.17534669999986363
processes=16 grid=4x4
iterations=1
gradient_norm=8.184527368939543e-08
residual_norm=211.84302919860733
CG_SECONDS=0.10979880000013509

M=80000 N=500
processes=4 grid=2x2
iterations=1
gradient_norm=5.878647710898793e-08
residual_norm=107.8913401021749
CG_SECONDS=0.07082349999836879
processes=9 grid=3x3
iterations=3
gradient_norm=1.8964142262130313e-08
residual_norm=124.48063966527856
CG_SECONDS=0.20952799999940908
processes=16 grid=4x4
iterations=1
gradient_norm=1.2310181977210454e-08
residual_norm=133.73040351816985
CG_SECONDS=0.07962580000094022

M=20000 N=1000 processes=4 grid=2x2
iterations=1
gradient_norm=4.08212143766252e-09
residual_norm=54.1973020068621
CG_SECONDS=0.03692560000126832
processes=9 grid=3x3
iterations=3
gradient_norm=4.483912031758921e-08
residual_norm=62.38761691653771
CG_SECONDS=0.07885600000008708
processes=16 grid=4x4
iterations=1
gradient_norm=1.173054148735276e-09
residual_norm=66.92642772382888
CG_SECONDS=0.09961370000019087
processes=16 grid=4x4
iterations=1
gradient_norm=1.173054148735276e-09
residual_norm=66.92642772382888
CG_SECONDS=0.09961370000019087

A: processes=4, run=1/5, time=0.101086s
A: processes=4, run=2/5, time=0.088691s
A: processes=4, run=3/5, time=0.141259s
A: processes=4, run=4/5, time=0.109566s
A: processes=4, run=5/5, time=0.109528s
A: processes=9, run=1/5, time=0.228958s
A: processes=9, run=2/5, time=0.219781s
A: processes=9, run=3/5, time=0.296620s
A: processes=9, run=4/5, time=0.226671s
A: processes=9, run=5/5, time=0.227473s
A: processes=16, run=1/5, time=0.171538s
A: processes=16, run=2/5, time=0.153735s
A: processes=16, run=3/5, time=0.148123s
A: processes=16, run=4/5, time=0.134068s
A: processes=16, run=5/5, time=0.141218s

Результаты сохранены в results/x_cart.dat

Результаты работы программ сохранены в папке results.
Графики сохранены в файлах results/speedup.png и results/efficiency.png

### Сравнительная таблица

| Реализация | 4 процесса, с | 9 процессов, с | 16 процессов, с |
|---|---:|---:|---:|
| Метод сопряжённых градиентов (ЛР3) | 23.045799 | 48.227434 | 29.104627 |
| Двумерная декомпозиция (ЛР5) | 11.1256461 | 15.0269046 | 1.3284308 |
| Декартова топология (ЛР6) | 0.088691 | 0.219781 | 0.134068 |

## Выводы

В ходе выполнения лабораторной работы № 6 была освоена техника создания и использования виртуальных топологий в MPI; были изучены функции `Create_cart`, `Shift` и `Sendrecv_replace` для оптимизации коммуникационных операций в параллельных алгоритмах, а также применение декартову топологию типа "тор" для оптимизации метода сопряжённых градиентов.
Реализация с декартовой топологией показала наилучшее время выполнения при всех трёх количествах процессов. При этом увеличение количества процессов не привело к монотонному сокращению времени выполнени. Это может быть связано с дополнительными затратами на обмен данными и синхронизацию процессов, а также с особенностями распределения вычислительной нагрузки.

### **Контрольные вопросы:**

1. Какие преимущества предоставляют виртуальные топологии по сравнению с ручным созданием коммуникаторов?
1) Упрощение программирования
2) Повышение мобильности кода
3) Оптимизация распределения процессов
4) Снижение риска ошибок
5) Гибкость для сложных сценариев
6) Упрощение отладки и анализа

2. Объясните назначение параметров функции `Create_cart`: `dims`, `periods`, `reorder`
`dims` задаёт число процессов вдоль каждого измерения решётки. Например, `(4, 4)` описывает двумерную решётку из 16 процессов.
`periods` определяет периодичность измерений: `True` означает соединение противоположных границ, `False` - отсутствие такого соединения.
`reorder` разрешает MPI менять ранги процессов при создании топологического коммуникатора, чтобы потенциально улучшить отображение на физическую систему.

3. В чем отличие между топологией "сетка" и топологией "тор"?
В топологии «сетка» узлы сети образуют регулярную многомерную решётку, где каждое ребро параллельно одной из осей решётки и соединяет два смежных узла вдоль неё. В такой топологии крайние узлы в каждом измерении не имеют дополнительных связей за пределами границ структуры.
В топологии «тор» крайние узлы в одном или нескольких измерениях соединены между собой циклически. Это устраняет границы решётки, делая структуру похожей на поверхность тора (бублика). 

4. Как функция `Shift` помогает определить соседей процесса в декартовой топологии?
`Shift(direction, disp)` возвращает два ранга: процесс-источник и процесс-назначение при сдвиге на `disp` позиций вдоль выбранного измерения. Для направления 0 в двумерной сетке определяются соседи сверху и снизу, для направления 1 - слева и справа. При периодических границах функция учитывает циклическое соединение краёв.

5. В чем преимущество функции `Sendrecv_replace` перед раздельным использованием `Send` и `Recv`?
В экономии ресурсов памяти и упрощении логики программы в конкретных сценариях обмена данными. 

6. Почему использование `Sendrecv_replace` может быть более эффективным, чем `Allreduce` в некоторых сценариях?
В небольших группах процессов и при регулярной соседской структуре обменов явная схема `Sendrecv_replace` может уменьшить дополнительные расходы на организацию универсальной коллективной операции и обеспечить предсказуемый маршрут передачи. Однако MPI-библиотеки часто имеют высокооптимизированные реализации `Allreduce`, поэтому преимущество необходимо подтверждать измерениями.

7. Какие ограничения имеет реализация с использованием виртуальных топологий?
Декартова топология требует корректного задания размерностей и числа процессов. В данной реализации дополнительно требуется квадратное число процессов. При использовании `reorder=True` нельзя считать, что декартовый ранг совпадает с исходным рангом `COMM_WORLD`. Ручная кольцевая редукция требует нескольких последовательных обменов и может проигрывать коллективным операциям. Также необходимо согласованно вызывать коммуникационные операции всеми участниками соответствующего коммуникатора.

8. Как параметр `reorder` влияет на производительность программы?
При `reorder=True` MPI может изменить соответствие между рангами процессов и позициями в топологии, чтобы потенциально разместить часто взаимодействующие процессы ближе друг к другу. Это может сократить коммуникационные задержки, но не гарантирует ускорения. Результат так или иначе зависит от MPI-реализации, аппаратной архитектуры и размещения процессов. При `reorder=False` исходный порядок рангов сохраняется.

9. В каких случаях использование виртуальных топологий наиболее оправдано?
Для задач с регулярной структурой взаимодействий - двумерных и трёхмерных сеточных расчётов, моделирования физических процессов, клеточных автоматов, обработки изображений и матричных алгоритмов с блочной декомпозицией. В таких задачах процессы регулярно обмениваются данными с соседями, поэтому топология упрощает программирование и адресацию.

10. Какие дополнительные оптимизации можно применить к реализации с виртуальными топологиями?
Можно применять неблокирующие обмены `Isend` и `Irecv` для перекрытия коммуникаций с вычислениями, использовать производные типы MPI для передачи блоков без дополнительной упаковки, выбирать прямоугольную сетку процессов под соотношение сторон матрицы, оптимизировать размещение процессов и применять гибридную схему MPI + OpenMP. Также следует сравнить ручную кольцевую редукцию с `Allreduce` и `Reduce_scatter`, подобрать размер сообщений и уменьшить число синхронизаций.