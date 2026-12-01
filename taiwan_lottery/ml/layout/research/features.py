"""Candidate features constructed from a masked board only."""
from functools import lru_cache

import numpy as np

FAMILIES = {
    "number": ("parity", "magnitude", "quantile", *(f"mod_{i}" for i in range(3, 11)),
               "last_digit", "digit_sum", "digital_root", "prime", "composite",
               "divisor_count", "nearest_square_distance", "number_rank"),
    "position": ("row", "col", "edge", "corner", "center_distance", "center_manhattan",
                 "row_parity", "col_parity", "region", "normalized_row", "normalized_col"),
    "interaction": ("mod_row", "mod_col", "rank_row", "rank_col", "digits_row", "digits_col",
                    "parity_row", "parity_col"),
    "conditional": ("absolute_gap", "signed_gap", *(f"gap_mod_{i}" for i in range(3, 11)),
                    "rank_gap", "nearest_visible_number", "visible_position_mapping",
                    "nearest_pair", "nearest_triple"),
    "spatial": ("row_mean_gap", "col_mean_gap", "neighbor_mean_gap", "two_hop_mean_gap",
                "neighbor_count", "two_hop_count", "nearest_visible_distance"),
}
FEATURES = tuple(name for family in FAMILIES.values() for name in family)


@lru_cache(maxsize=400)
def divisors(n):
    return sum(n % i == 0 for i in range(1, n+1))


def candidate_features(cells, rows, cols, target):
    cells = np.asarray(cells)
    missing = np.flatnonzero(cells == 0)
    visible = np.flatnonzero(cells)
    values = cells[visible]
    n, m = len(cells), len(missing)
    r, c = np.divmod(missing, cols)
    y, x = r/max(1, rows-1), c/max(1, cols-1)
    digit_sum = sum(map(int, str(target)))
    rank = target/n
    d = divisors(target)
    squ = int(np.sqrt(target))
    def tile(v):
        return np.full(m, v)
    numbers = (target % 2, target, min(3, (target-1)*4//n),
               *(target % i for i in range(3, 11)), target % 10, digit_sum, 1+(target-1)%9,
               d == 2, d > 2, d, min(target-squ*squ, (squ+1)**2-target), rank)
    row_end, col_end = (r == 0)|(r == rows-1), (c == 0)|(c == cols-1)
    positions = (r, c, row_end|col_end, row_end&col_end, np.hypot(y-.5, x-.5),
                 abs(y-.5)+abs(x-.5), r%2, c%2, 2*(y>=.5)+(x>=.5), y, x)
    interactions = (target%(r+1), target%(c+1), rank*y, rank*x, digit_sum*y, digit_sum*x,
                    (target%2)*(r%2), (target%2)*(c%2))
    if not len(visible):
        context = [tile(0)]*(len(FAMILIES["conditional"])+len(FAMILIES["spatial"]))
    else:
        vr, vc = np.divmod(visible, cols)
        dy, dx = abs(r[:,None]-vr), abs(c[:,None]-vc)
        distance = dy+dx
        order = np.argsort(distance, axis=1, kind="stable")
        neighbors = values[order]
        signed = target-neighbors[:,0]
        gap = abs(signed)/n
        def mean_gap(mask):
            return (mask*abs(values-target)/n).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
        number_near = int(np.argmin(abs(values-target)))
        mapping = ((values-target)/n/(1+distance)).sum(axis=1)/len(values)
        context = [gap, signed/n, *(signed%i for i in range(3,11)),
                   abs((values[None,:]<target).sum()- (values[None,:]<neighbors[:,0,None]).sum(axis=1))/n,
                   distance[:,number_near], mapping,
                   np.prod((neighbors[:,:2]-target)/n, axis=1),
                   np.prod((neighbors[:,:3]-target)/n, axis=1),
                   mean_gap(dy==0), mean_gap(dx==0), mean_gap(distance==1), mean_gap(distance<=2),
                   (distance==1).sum(axis=1), (distance<=2).sum(axis=1), distance.min(axis=1)]
    return np.column_stack([*(tile(v) for v in numbers), *positions, *interactions, *context]).astype(float)
