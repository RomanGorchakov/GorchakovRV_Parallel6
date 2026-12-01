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
