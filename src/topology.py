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
