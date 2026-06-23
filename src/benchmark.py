import argparse
import os
import re
import subprocess
import sys

import sequential

HERE = os.path.dirname(os.path.abspath(__file__))
MPI_SCRIPT = os.path.join(HERE, "mpi_cf.py")
TIME_RE = re.compile(r"MPI_TIME size=(\d+) time=([0-9.]+)")


def run_mpi(n_procs, users, topn, topk):
    cmd = ["mpiexec", "-n", str(n_procs), sys.executable, MPI_SCRIPT,
           "--quiet", "--topn", str(topn), "--topk", str(topk),
           "--users", *map(str, users)]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE)
    if out.returncode != 0:
        sys.stderr.write(out.stdout + "\n" + out.stderr + "\n")
        raise RuntimeError(f"mpiexec -n {n_procs} завершился с ошибкой")
    m = TIME_RE.search(out.stdout)
    if not m:
        raise RuntimeError(f"Не найдено время в выводе:\n{out.stdout}")
    return float(m.group(2))


def parse_args():
    p = argparse.ArgumentParser(description="Бенчмарк ускорения MPI vs seq")
    p.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--users", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--topn", type=int, default=10)
    p.add_argument("--topk", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()

    print("Эталон: последовательная реализация")
    t_seq, _, _ = sequential.run(args.users, topn=args.topn, topk=args.topk,
                                 verbose=False)
    print(f"T_seq = {t_seq:.4f} c\n")

    print(f"{'процессы':>10} {'время, c':>12} {'ускорение':>12} {'эффект.':>10}")
    print("-" * 48)
    for np_ in args.procs:
        t_par = run_mpi(np_, args.users, args.topn, args.topk)
        speedup = t_seq / t_par
        efficiency = speedup / np_
        print(f"{np_:>10} {t_par:>12.4f} {speedup:>12.2f} {efficiency:>10.2f}")


if __name__ == "__main__":
    main()
