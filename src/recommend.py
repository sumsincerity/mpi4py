import numpy as np
from scipy.sparse import csr_matrix, diags

RATING_MIN = 0.5
RATING_MAX = 5.0


class CFModel:
    def __init__(self, R, Rc, Rc_norm, means):
        self.R = R
        self.Rc = Rc
        self.Rc_norm = Rc_norm
        self.means = means

    @property
    def n_items(self):
        return self.R.shape[1]


def prepare_model(R):
    R = R.tocsc().astype(np.float64)

    sums = np.asarray(R.sum(axis=0)).ravel()
    counts = R.getnnz(axis=0)
    means = np.zeros(R.shape[1], dtype=np.float64)
    nz = counts > 0
    means[nz] = sums[nz] / counts[nz]

    coo = R.tocoo()
    centered = coo.data - means[coo.col]
    Rc = csr_matrix((centered, (coo.row, coo.col)), shape=R.shape)

    Rc_csc = Rc.tocsc()
    norms = np.sqrt(np.asarray(Rc_csc.multiply(Rc_csc).sum(axis=0)).ravel())
    norms[norms == 0] = 1.0
    Rc_norm = (Rc_csc @ diags(1.0 / norms)).tocsc()

    return CFModel(R.tocsr(), Rc.tocsr(), Rc_norm, means)


def block_partition(n_items, rank, size):
    base = n_items // size
    rem = n_items % size
    start = rank * base + min(rank, rem)
    count = base + (1 if rank < rem else 0)
    return start, start + count


def _topk_filter(sim_block, topk):
    if topk is None or topk >= sim_block.shape[1]:
        return sim_block
    n_items = sim_block.shape[1]
    idx = np.argpartition(sim_block, n_items - topk, axis=1)[:, n_items - topk:]
    filtered = np.zeros_like(sim_block)
    rows = np.arange(sim_block.shape[0])[:, None]
    filtered[rows, idx] = sim_block[rows, idx]
    return filtered


def compute_block_scores(model, user_indices, item_start, item_stop, topk):
    n_block = item_stop - item_start
    if n_block <= 0:
        empty = np.zeros((len(user_indices), 0), dtype=np.float64)
        return empty, empty

    block = model.Rc_norm[:, item_start:item_stop]
    sim = (block.T @ model.Rc_norm).toarray()
    sim = _topk_filter(sim, topk)

    Ruc = model.Rc[user_indices, :].toarray()
    mask = (model.R[user_indices, :].toarray() != 0).astype(np.float64)

    numerator = Ruc @ sim.T
    denominator = mask @ np.abs(sim).T
    support = mask @ (sim != 0).astype(np.float64).T

    safe_denom = np.where(denominator == 0, 1.0, denominator)
    mean_block = model.means[item_start:item_stop]
    scores = mean_block[None, :] + numerator / safe_denom
    scores = np.clip(scores, RATING_MIN, RATING_MAX)

    scores[support == 0] = -np.inf
    return scores, support


def top_n(scores_full, support_full, model, user_indices, n, min_support=3):
    results = []
    Ru = model.R[user_indices, :].toarray()
    masked = scores_full.copy()
    masked[Ru != 0] = -np.inf

    for u in range(masked.shape[0]):
        row = masked[u]
        sup = support_full[u]
        valid = np.where(np.isfinite(row))[0]
        valid = valid[np.argsort(row[valid])[::-1]]

        strong = [i for i in valid if sup[i] >= min_support]
        weak = [i for i in valid if sup[i] < min_support]
        chosen = (strong + weak)[:n]
        results.append([(int(i), float(row[i])) for i in chosen])
    return results
