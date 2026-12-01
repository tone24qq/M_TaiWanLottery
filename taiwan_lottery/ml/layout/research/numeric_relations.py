"""Experimental numeric features and constrained counterfactuals for masked grids."""
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax


@lru_cache(maxsize=16)
def number_bank(n):
    t = np.arange(1, n+1)[:, None]
    x = t.T
    gap = x-t
    tail = x % 10-t % 10
    sums = np.array([sum(map(int, str(i))) for i in t[:, 0]])[:, None]
    rev = np.array([int(str(i)[::-1]) for i in t[:, 0]])[:, None]
    ones = np.ones((n, n))
    families = {
        "multiple_of_10": {**{f"delta_{d}": gap == d for d in (-30,-20,-10,10,20,30)},
                           "decade": x//10 == t//10},
        "difference": {"signed": gap/n, "absolute": abs(gap)/n,
                       **{f"mod_{m}": (gap % m) == 0 for m in (5,9,10)},
                       "near_rank": 1/(1+abs(gap))},
        "tail_resonance": {"same_tail": tail == 0, "tail_distance": abs(tail)/9,
                           "adjacent_tail": abs(tail) == 1, "tail_complement": (x%10+t%10)==9},
        "reversal": {"reverse": x == rev},
        "digit_sum": {"same_sum": sums == sums.T, "same_root": (t-1)%9 == (x-1)%9,
                      "sum_gap": abs(sums-sums.T)/sums.max(),
                      "reverse_same_sum": (x == rev)&(sums == sums.T)},
        "spatial_transform": {"complement_10": x+t == 10, "complement_100": x+t == 100,
                              "board_complement": x+t == n+1, "all": ones,
                              "parity": t%2 == x%2, "magnitude": (t-1)*4//n == (x-1)*4//n,
                              "rank": np.broadcast_to(x/n,(n,n))},
    }
    names = [(family, relation) for family, relations in families.items() for relation in relations]
    bank = np.stack([np.asarray(families[f][k], dtype=float) for f,k in names], axis=-1)
    return names, bank


@lru_cache(maxsize=16)
def space_bank(rows, cols):
    r,c = np.divmod(np.arange(rows*cols), cols)
    dr,dc = r[None,:]-r[:,None], c[None,:]-c[:,None]
    distance = abs(dr)+abs(dc)
    half_r,half_c = 2*r >= rows,2*c >= cols
    props = {"row": dr==0, "col": dc==0, "diagonal": abs(dr)==abs(dc),
             "dr": dr/max(1,rows-1), "dc": dc/max(1,cols-1),
             "manhattan": distance/max(1,rows+cols-2),
             "euclidean": np.hypot(dr,dc)/np.hypot(rows-1,cols-1),
             "adjacent": distance==1, "two_steps": distance==2,
             "mirror_lr": (dr==0)&(c[:,None]+c==cols-1),
             "mirror_ud": (dc==0)&(r[:,None]+r==rows-1),
             "rotate": (c[:,None]+c==cols-1)&(r[:,None]+r==rows-1),
             "same_region": (half_r[:,None]==half_r)&(half_c[:,None]==half_c),
             "opposite_region": (half_r[:,None]!=half_r)&(half_c[:,None]!=half_c)}
    return props, distance, np.column_stack((r,c))


def feature_names(rows, cols):
    names,_ = number_bank(rows*cols)
    props,_,_ = space_bank(rows, cols)
    return [(f,k,p) for f,k in names for p in props] + [
        ("difference","arithmetic_midpoint","distance"),
        ("multiple_of_10","decade_midpoint","distance"),
        ("tail_resonance","tail_centroid","distance"),
        ("difference","nearest_visible_value","distance")]


def feature_matrix(cells, rows, cols, targets=None, local=False):
    """Return [number, candidate cell, feature] from all visible anchors or adjacent anchors."""
    board = np.asarray([x or 0 for x in cells], dtype=int)
    n = rows*cols
    visible, unknown = np.flatnonzero(board), np.flatnonzero(board==0)
    remaining = np.setdiff1d(np.arange(1,n+1), board[visible])
    targets = remaining if targets is None else np.asarray(targets, dtype=int)
    values = board[visible]
    _,bank = number_bank(n)
    props, distance, points = space_bank(rows,cols)
    link = np.ix_(unknown,visible)
    space = np.stack([a[link] for a in props.values()],axis=-1)
    allow = distance[link]==1 if local else np.ones(space.shape[:2], dtype=bool)
    relation = bank[targets[:,None]-1,values-1]
    weighted = np.einsum("tvf,cv->tcf", abs(relation), allow)
    moments = np.einsum("tvf,cvp->tcfp", relation, space*allow[...,None], optimize=True)
    moments /= np.maximum(weighted[...,None],1)
    triples = np.zeros((len(targets),len(unknown),4))
    if len(visible):
        for i,t in enumerate(targets):
            near = abs(values-t)==abs(values-t).min()
            gap = values-t
            tail = values%10==t%10
            triples[i,:,3] = (distance[link][:,near]*allow[:,near]).sum(axis=1)/np.maximum(allow[:,near].sum(axis=1),1)
            for j,allowed in enumerate(allow):
                pivot = ((gap[:,None]+gap)==0)&np.triu(np.ones((len(values),len(values)),bool),1)
                pivot &= allowed[:,None]&allowed
                for k,mask in enumerate((pivot,pivot&(gap[:,None]%10==0))):
                    a,b = np.where(mask)
                    if len(a):
                        center = (points[visible[a]]+points[visible[b]])/2
                        triples[i,j,k] = np.linalg.norm(center-points[unknown[j]],axis=1).mean()
                if np.count_nonzero(tail&allowed)>=2:
                    triples[i,j,2] = np.linalg.norm(points[visible[tail&allowed]].mean(axis=0)-points[unknown[j]])
    return np.concatenate((moments.reshape(len(targets),len(unknown),-1), triples),axis=-1)


def forced_assignment(logits, target_index):
    """Optimal total score for each forced target position, plus the unconstrained bijection."""
    a = np.asarray(logits)
    rows, columns = linear_sum_assignment(a, maximize=True)
    others = np.arange(len(a)) != target_index
    values = np.empty(len(a))
    for j in range(len(a)):
        complement = a[np.ix_(others,np.arange(len(a))!=j)]
        rr, cc = linear_sum_assignment(complement, maximize=True)
        values[j] = a[target_index,j]+complement[rr,cc].sum()
    return values, int(columns[np.flatnonzero(rows==target_index)[0]])


def research_scores(cells, rows, cols, target, weights, position=None):
    """Feature-family scores, assignment counterfactuals and experimental score matrix."""
    cells = [x or 0 for x in cells]
    unknown = np.flatnonzero(np.asarray(cells)==0)
    missing = np.setdiff1d(np.arange(1,rows*cols+1), cells)
    idx = int(np.flatnonzero(missing==target)[0])
    names = feature_names(rows,cols)
    w = np.asarray(weights)
    whole = feature_matrix(cells,rows,cols)
    family = {f:softmax(whole[...,selected]@w[selected],axis=1)
              for f in dict.fromkeys(k[0] for k in names)
              if (selected := np.array([k[0]==f for k in names])).any()}
    grid = whole@w
    pos = np.zeros_like(grid) if position is None else np.log(position[np.ix_(missing-1,unknown)])
    forced, assignment = forced_assignment(grid+pos,idx)
    return {"score_kind":"experimental_research_score","unknown":unknown,"missing":missing,
            "family":family,"whole":softmax(grid[idx]),"remaining":softmax(forced_assignment(pos,idx)[0]),
            "global":softmax(forced),"assignment_cell":int(unknown[assignment]),
            "counterfactual_whole_board_score":forced,"numeric_relation_research_score":softmax(grid,axis=1)}
