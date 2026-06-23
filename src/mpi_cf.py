import argparse

from mpi4py import MPI

from data import load_dataset
from recommend import (block_partition, compute_block_scores, prepare_model,
                       top_n)


def parse_args():
    p = argparse.ArgumentParser(description="Распределённая item-based CF (MPI)")
    p.add_argument("--users", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--topn", type=int, default=10)
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--minsup", type=int, default=3,
                   help="мин. число соседей для рекомендации")
    p.add_argument("--quiet", action="store_true",
                   help="печатать только строку с временем (для бенчмарка)")
    return p.parse_args()


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    args = parse_args()

    if rank == 0:
        ds = load_dataset()
        user_indices = [ds.user_index[uid] for uid in args.users]
        payload = {"R": ds.R, "user_indices": user_indices,
                   "n_items": ds.n_items}
    else:
        payload = None

    payload = comm.bcast(payload, root=0)
    R = payload["R"]
    user_indices = payload["user_indices"]
    n_items = payload["n_items"]

    comm.Barrier()
    t0 = MPI.Wtime()

    model = prepare_model(R)
    start, stop = block_partition(n_items, rank, size)
    local_scores, local_support = compute_block_scores(model, user_indices,
                                                       start, stop, args.topk)

    gathered = comm.gather((start, stop, local_scores, local_support), root=0)

    comm.Barrier()
    elapsed = MPI.Wtime() - t0

    if rank == 0:
        import numpy as np
        n_users = len(user_indices)
        scores_full = np.zeros((n_users, n_items), dtype=np.float64)
        support_full = np.zeros((n_users, n_items), dtype=np.float64)
        for s, e, block, sup in gathered:
            if e > s:
                scores_full[:, s:e] = block
                support_full[:, s:e] = sup

        recs = top_n(scores_full, support_full, model, user_indices,
                     args.topn, min_support=args.minsup)

        if not args.quiet:
            for uid, rec in zip(args.users, recs):
                print(f"\nПользователь {uid}: top-{args.topn} рекомендаций")
                for item_idx, score in rec:
                    movie_id = int(ds.movie_ids[item_idx])
                    print(f"  {ds.title(movie_id):60s}  оценка={score:.3f}")

        print(f"MPI_TIME size={size} time={elapsed:.6f}")


if __name__ == "__main__":
    main()
