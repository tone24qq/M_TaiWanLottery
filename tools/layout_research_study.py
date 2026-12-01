"""Fit a private Calc research artifact, then score a separately hashed fresh batch."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm

from taiwan_lottery.ml.layout.research.features import FEATURES, FAMILIES, candidate_features
from taiwan_lottery.ml.layout.research.model import NAMES, geometric, pairwise_preference, permutation_marginals, sequential_marginals


WIDTHS = [20,40,60,80,100,120,160]
ROWS, COLS, M = 8, 5, 10


def read(root, phase):
    info = json.loads((root/f"{phase}.json").read_text())
    raw = (root/f"{phase}.bin").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["data_sha256"]
    data = np.frombuffer(raw, dtype=np.uint8).reshape(info["count"], sum(WIDTHS))
    d = data[:,20:60]
    assert np.all(np.sort(d,axis=1)==np.arange(1,41))
    keys = [row.tobytes() for row in d]
    assert len(set(keys)) == len(keys)
    # Unknown print direction is modeled by balancing the two compatible rotations.
    portrait = np.empty_like(d)
    for offset, turns in ((0,1),(1,3)):
        portrait[offset::2] = np.rot90(d[offset::2].reshape(-1,8,5).transpose(0,2,1),
                                       turns, axes=(1,2)).reshape(-1,40)
    return portrait, set(keys), info


def cases(data, seed, target=None):
    rng = np.random.default_rng(seed)
    result = []
    for complete in data:
        value = target or int(rng.integers(1,41))
        actual = int(np.flatnonzero(complete==value)[0])
        others = rng.choice(np.delete(np.arange(40),actual), M-1, replace=False)
        unseen = np.sort(np.r_[actual,others])
        masked = complete.copy()
        masked[unseen] = 0
        outcome = int(np.searchsorted(unseen, actual))
        result.append((masked.tolist(),value,outcome))
    return result


def matrix(batch):
    x = np.asarray([candidate_features(c,ROWS,COLS,t) for c,t,_ in batch])
    return x, np.asarray([y for _,_,y in batch])


def bh(p):
    i = np.argsort(p)
    ans = np.empty_like(p)
    ans[i] = np.minimum(1,np.minimum.accumulate((p[i]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    return ans


def search(x,y,xv,yv):
    def residual(a,outcomes):
        # Within-board centered indicators condition the null on the revealed board and candidate set.
        thresholds = np.quantile(a,[.25,.50,.75],axis=1).transpose(1,0,2)
        z = (a[:,:,None,:]>thresholds[:,None,:,:]).astype(float)
        return z[np.arange(len(z)),outcomes]-z.mean(axis=1)
    def test(z):
        avg = z.mean(axis=0)
        sd = z.std(axis=0,ddof=1)
        statistic = np.divide(avg*np.sqrt(len(z)),sd,out=np.zeros_like(avg),where=sd>0)
        return avg, bh((2*norm.sf(abs(statistic))).ravel()).reshape(avg.shape)
    dev,qd = test(residual(x,y))
    val,qv = test(residual(xv,yv))
    selected = np.flatnonzero(((qd<.05)&(qv<.05)&(dev*val>0)).any(axis=0))
    return selected, {"tests":int(qd.size),"development_pass":int((qd<.05).sum()),
                      "validation_replicated":int(((qd<.05)&(qv<.05)&(dev*val>0)).sum()),
                      "selected":[FEATURES[i] for i in selected]}


def regression(x, y, features):
    out = np.zeros(x.shape[-1])
    if not len(features):
        return out
    x = x[...,features].copy()
    def loss(w):
        p = softmax(x@w,axis=1)
        g = p.copy()
        g[np.arange(len(y)),y] -= 1
        return -np.log(p[np.arange(len(y)),y]).mean()+.025*(w@w), (g[:,:,None]*x).sum(axis=(0,1))/len(y)+.05*w
    res = minimize(loss,np.zeros(len(features)),jac=True,method="L-BFGS-B")
    if not res.success:
        raise RuntimeError(res.message)
    out[features] = res.x
    return out


def signals(batch, model):
    cells = np.asarray([c for c,_,_ in batch])
    targets = np.asarray([t for _,t,_ in batch])
    unknown = np.where(cells==0)[1].reshape(-1,M)
    present = (cells[:,:,None]==np.arange(1,41)).any(axis=1)
    missing = np.where(~present)[1].reshape(-1,M)+1
    ix = (missing==targets[:,None]).argmax(axis=1)
    positions = np.asarray(model["position"])[missing[:,:,None]-1,unknown[:,None,:]]
    perm = np.concatenate([permutation_marginals(chunk) for chunk in np.array_split(positions,8)])
    pl = np.concatenate([sequential_marginals(chunk) for chunk in np.array_split(positions,8)])
    prior = np.asarray(model["corpus"])
    local = np.empty((len(batch),M))
    for i,(board,target) in enumerate(zip(cells,targets,strict=True)):
        visible = np.flatnonzero(board)
        weights = np.exp(.6*(prior[:,visible]==board[visible]).sum(axis=1))
        local[i] = 1+((prior[:,unknown[i]]==target)*weights[:,None]).sum(axis=0)
    data,_=matrix(batch)
    centered=(data-data.mean(axis=1,keepdims=True))/np.asarray(model["scales"])
    rows=np.arange(len(batch))
    logits=[np.log(positions[rows,ix]),np.log(perm[rows,ix]),np.log(local),np.log(pl[rows,ix]),
            *(centered @ np.asarray(model["coefficients"][name]) for name in NAMES[4:])]
    return softmax(np.stack(logits,axis=1),axis=-1)


def pool_fit(p,y):
    k=p.shape[1]
    equal=np.full(k,1/k)
    error=-np.log(p[np.arange(len(y)),:,y]).mean(axis=0)
    flattened=np.log(p).transpose(1,0,2).reshape(k,-1)
    flattened-=flattened.mean(axis=1,keepdims=True)
    n=np.linalg.norm(flattened,axis=1)
    correlation=np.divide(flattened@flattened.T,n[:,None]*n,out=np.zeros((k,k)),where=n[:,None]*n>0)
    np.fill_diagonal(correlation,0)
    discount=1/(1+np.maximum(correlation,0).sum(axis=1))
    reliability=softmax(-50*error)
    def stack(a):
        e=np.full(a.shape[1],1/a.shape[1])
        def loss(w):
            q=geometric(a,w)
            return -np.log(q[np.arange(len(y)),y]).mean()+.003*((w-e)**2).sum()
        fit=minimize(loss,e,method="SLSQP",bounds=[(.02,1)]*len(e),
                     constraints={"type":"eq","fun":lambda w:w.sum()-1})
        if not fit.success:
            raise RuntimeError(fit.message)
        return fit.x
    first,second=stack(p[:,:4]),stack(p[:,4:])
    groups=np.stack([geometric(p[:,:4],first),geometric(p[:,4:],second)],axis=1)
    middle=stack(groups)
    w=reliability*discount;w/=w.sum()
    return {"equal":equal.tolist(),"reliability":reliability.tolist(),"stack":stack(p).tolist(),
            "hierarchical":np.r_[middle[0]*first,middle[1]*second].tolist(),
            "log_pool":w.tolist(),"correlation_discount":discount.tolist(),
            "best_single":NAMES[int(error.argmin())]}


def methods(p,pool):
    return {
        "uniform":np.full_like(p[:,0],.1), "current_arithmetic_consensus":np.full_like(p[:,0],.1),
        **{k:p[:,i] for i,k in enumerate(NAMES)},
        "pairwise_preference":pairwise_preference(p[:,NAMES.index("ml")]),
        "best_single":p[:,NAMES.index(pool["best_single"])],
        "arithmetic_mean":p.mean(axis=1),
        "reliability_mean":np.sum(p*np.asarray(pool["reliability"])[None,:,None],axis=1),
        "stacking":geometric(p,np.asarray(pool["stack"])),
        "hierarchical_stacking":geometric(p,np.asarray(pool["hierarchical"])),
        "log_pool":geometric(p,np.asarray(pool["log_pool"])),
        "product_of_experts":geometric(p,np.asarray(pool["log_pool"]),len(NAMES)),
        "research_final":geometric(p,np.asarray(pool["log_pool"])),
    }


def evaluation(p,y,base_rank,indices):
    order=np.argsort(-p,axis=1,kind="stable")
    rank=(order==y[:,None]).argmax(axis=1)+1
    target=p[np.arange(len(y)),y]
    delta={"top1":(rank<=1).astype(float)-(base_rank<=1),
           "top3":(rank<=3).astype(float)-(base_rank<=3),
           "top5":(rank<=5).astype(float)-(base_rank<=5),
           "log_loss_gain":np.log(target*M)}
    ci={k: np.quantile(v[indices].mean(axis=1),[.025,.975]).tolist() for k,v in delta.items()}
    p_values = {}
    for key,v in delta.items():
        sd = v.std(ddof=1)
        p_values[key] = float(2*norm.sf(abs(v.mean()*np.sqrt(len(v))/sd))) if sd else 1.
    confidence=p.max(axis=1)
    bins=[]
    for b in np.linspace(.1,.9,9):
        who=(confidence>=b)&(confidence<b+.1+(1e-10 if b>.89 else 0))
        if who.any():
            bins.append({"n":int(who.sum()),"mean_score":float(confidence[who].mean()),
                         "hit":float((rank[who]==1).mean())})
    return {**{f"top{k}":float((rank<=k).mean()) for k in (1,3,5)},
            "mrr":float(np.mean(1/rank)), "mean_rank":float(rank.mean()),
            "log_loss":float(-np.log(target).mean()),"brier":float((1+np.square(p).sum(axis=1)-2*target).mean()),
            "entropy":float((-p*np.log(p)).sum(axis=1).mean()), "calibration_bins":bins,
            "uplift":{k:float(v.mean()) for k,v in delta.items()},"paired_ci_95":ci,"nominal_p":p_values}


def empirical_mi(feature, y, thresholds):
    """Marginal MI between candidate feature bin and the binary hit label."""
    bins=(feature[:,:,None]>thresholds).sum(axis=-1)
    hit=np.arange(M)[None,:]==y[:,None]
    joint=np.zeros((2,len(thresholds)+1))
    np.add.at(joint,(hit.astype(int),bins),1.)
    joint/=joint.sum()
    independent=joint.sum(axis=1)[:,None]*joint.sum(axis=0)
    used=joint>0
    return float(np.sum(joint[used]*np.log(joint[used]/independent[used])))


def main(args):
    path=args.output
    if args.stage=="fit":
        d,dk,di=read(args.corpus,"development")
        v,vk,vi=read(args.corpus,"validation")
        assert not dk&vk and di["source_sha"]==vi["source_sha"] and di["engine_version"]==vi["engine_version"]
        dev,val=cases(d,112),cases(v,456)
        x,y=matrix(dev)
        xv,yv=matrix(val)
        scales=np.maximum(x.reshape(-1,len(FEATURES)).std(axis=0),.01)
        selected,search_report=search(x,y,xv,yv)
        centered=(x-x.mean(axis=1,keepdims=True))/scales
        position=np.stack([np.bincount(d[:,j],minlength=41)[1:]+1 for j in range(40)],axis=1)
        spatial=[FEATURES.index(k) for k in FAMILIES["spatial"]+FAMILIES["position"]]
        coefficients={k:regression(centered,y,v).tolist() for k,v in
                      [("cmi",selected),("spatial",spatial),("ml",list(range(len(FEATURES))))]}
        # Conditional score gain and leave-family-out increment are model-based information bounds.
        info={}
        vcent=(xv-xv.mean(axis=1,keepdims=True))/scales
        def gain(a):
            return float(np.log(softmax(a,axis=1)[np.arange(len(yv)),yv]*M).mean())
        joint=gain(vcent@coefficients["ml"])
        for name,keys in FAMILIES.items():
            cols=[FEATURES.index(key) for key in keys]
            single=regression(centered,y,cols)
            rest=regression(centered,y,[i for i in range(len(FEATURES)) if i not in cols])
            a,b=gain(vcent@single),gain(vcent@rest)
            info[name]={"marginal_candidate_mi_nats":{FEATURES[i]:empirical_mi(
                            xv[...,i],yv,np.quantile(x[...,i],[.25,.5,.75])) for i in cols},
                        "conditional_log_score_gain":a,"joint_log_score_gain":joint,
                        "conditional_increment":joint-b,"redundancy_proxy":a+b-joint}
        model={"version":1,"geometry":[8,5,10],"source":di["source_sha"],"engine":di["engine_version"],
               "position":position.tolist(),"corpus":d.tolist(),"scales":scales.tolist(),
               "coefficients":coefficients,"benchmark":{"search":search_report,"information":info,
               "development":len(d),"validation":len(v)}}
        model["pool"]=pool_fit(signals(val,model),yv)
        with path.open("x") as f:json.dump(model,f)
    else:
        model=json.loads(path.read_text())
        d,dk,di=read(args.corpus,"development")
        _,vk,_=read(args.corpus,"validation")
        w,wk,wi=read(args.corpus,args.fresh_phase)
        assert not dk&wk and not vk&wk and model["source"]==wi["source_sha"] and model["engine"]==wi["engine_version"]
        frozen=cases(w,611,target=19)
        y=np.asarray([i for _,_,i in frozen])
        p=signals(frozen,model)
        ix=np.random.default_rng(65).integers(len(y),size=(1200,len(y)))
        table={k:evaluation(v,y,y+1,ix) for k,v in methods(p,model["pool"]).items()}
        tests = sorted((p,name,metric) for name,row in table.items()
                       for metric,p in row["nominal_p"].items())
        previous = 0.
        for index,(p,name,metric) in enumerate(tests):
            previous = max(previous,min(1.,(len(tests)-index)*p))
            table[name].setdefault("holm_p",{})[metric] = previous
        report={"artifact_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"fresh_n":len(y),
                "fresh_phase_sha256":wi["data_sha256"],"target":19,"metrics":table}
        with path.with_suffix(".fresh.json").open("x") as f:json.dump(report,f,indent=2)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","fresh"])
    parser.add_argument("--corpus",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--fresh-phase",default="later")
    main(parser.parse_args())
