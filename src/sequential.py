import argparse
import time

from data import load_dataset
from recommend import compute_block_scores, prepare_model, top_n


def run(target_user_ids, topn=10, topk=50, min_support=3, verbose=True):
    ds = load_dataset()

    # внешние userId -> внутренние индексы
    user_indices = [ds.user_index[uid] for uid in target_user_ids]

    t0 = time.perf_counter()
    model = prepare_model(ds.R)
    scores, support = compute_block_scores(model, user_indices, 0,
                                           ds.n_items, topk)
    recs = top_n(scores, support, model, user_indices, topn,
                 min_support=min_support)
    compute_time = time.perf_counter() - t0

    if verbose:
        for uid, rec in zip(target_user_ids, recs):
            print(f"\nПользователь {uid}: top-{topn} рекомендаций")
            for item_idx, score in rec:
                movie_id = int(ds.movie_ids[item_idx])
                print(f"  {ds.title(movie_id):60s}  оценка={score:.3f}")
        print(f"\n[seq] время вычислений: {compute_time:.4f} c")

    return compute_time, recs, ds


def parse_args():
    p = argparse.ArgumentParser(description="Последовательная item-based CF")
    p.add_argument("--users", type=int, nargs="+", default=[1, 2, 3],
                   help="список userId, для которых строим рекомендации")
    p.add_argument("--topn", type=int, default=10, help="число рекомендаций")
    p.add_argument("--topk", type=int, default=50, help="число соседей в KNN")
    p.add_argument("--minsup", type=int, default=3,
                   help="мин. число соседей для рекомендации")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.users, topn=args.topn, topk=args.topk, min_support=args.minsup)
