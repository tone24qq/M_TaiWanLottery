"""Offline numeric-relation study. Reads private inputs and writes only external reports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import norm

from layout_research_study import bh, cases, empirical_mi, read, regression, signals
from taiwan_lottery.ml.layout.research.model import permutation_marginals
from taiwan_lottery.ml.layout.research.numeric_relations import (
    feature_matrix, feature_names, forced_assignment, research_scores,
)


def feature_batch(batch, rows, cols, local=False):
    return np.stack([feature_matrix(c,rows,cols,[t],local)[0] for c,t,_ in batch])


def test(features, outcome, threshold):
    z = features > threshold
    expected = z.mean(axis=1)
    observed = z[np.arange(len(z)),outcome]
    effect = observed-expected
    sd = effect.std(axis=0,ddof=1)
    statistic = np.divide(effect.mean(axis=0)*np.sqrt(len(z)),sd,
                          where=sd>0,out=np.zeros(effect.shape[1]))
    p = 2*norm.sf(abs(statistic))
    return dict(n=len(z),informative=(expected*(1-expected)>0).sum(axis=0),
                observed=observed.mean(axis=0), expected=expected.mean(axis=0),
                effect=effect.mean(axis=0),p=p,q=bh(p))


def position_prior(data):
    counts = np.ones((data.shape[1],data.shape[1]))
    np.add.at(counts,(data.astype(int)-1,np.arange(data.shape[1])),1)
    return counts/counts.sum(axis=1,keepdims=True)


def fit_scope(x,y,v,yv):
    threshold = np.median(x.reshape(-1,x.shape[-1]),axis=0)
    development, validation = test(x,y,threshold),test(v,yv,threshold)
    active = np.flatnonzero((development["q"]<.05)&(validation["q"]<.05)&
                            (development["effect"]*validation["effect"]>0))
    # Exploratory shrinkage is retained independently of the FDR-gated model.
    mean = x.mean(axis=1,keepdims=True)
    scale = np.maximum((x-mean).std(axis=(0,1)),.03)
    centered = (x-mean)/scale
    exploratory = regression(centered,y,np.arange(x.shape[-1]))/scale
    gated = regression(centered,y,active)/scale
    return threshold, development, validation, active, exploratory, gated


def score_batch(batch,rows,cols,w,local_w,gated,prior):
    out = {}
    matching_weights, target_indices = [], []
    for cells,target,_ in batch:
        q = research_scores(cells,rows,cols,target,w,prior)
        m, missing, unknown = len(q["unknown"]),q["missing"],q["unknown"]
        i = int(np.flatnonzero(missing==target)[0])
        local = softmax(feature_matrix(cells,rows,cols,[target],True)[0]@local_w)
        gate = softmax(feature_matrix(cells,rows,cols,[target])[0]@gated)
        pos = np.log(prior[np.ix_(missing-1,unknown)])
        rel = np.log(q["numeric_relation_research_score"])
        matching_weights.append(np.exp(rel+pos))
        target_indices.append(i)
        d = {"uniform":np.full(m,1/m),"local_only":local,"whole_only":q["whole"],
             "remaining_only":q["remaining"],"unconstrained_numeric_position":softmax(rel[i]+pos[i]),
             "whole_global_assignment":q["global"],
             "numeric_relation_only":q["whole"],"fdr_gated":gate,
             "numeric_exact_bijection":softmax(forced_assignment(rel,i)[0]),
             **{k:v[i] for k,v in q["family"].items()}}
        for k,v in d.items():
            out.setdefault(k,[]).append(v)
    weights=np.asarray(matching_weights)
    marginals=np.concatenate([permutation_marginals(w) for w in np.array_split(weights, max(1,len(weights)//128))])
    out["whole_remaining"]=marginals[np.arange(len(batch)),target_indices]
    return {k:np.stack(v) for k,v in out.items()}


def loss(p,y):
    return float(-np.log(p[np.arange(len(y)),y]).mean())


def evaluate(p,y,independent=False):
    truth = p[np.arange(len(y)),y,None]
    ahead = (p>truth+1e-12).sum(axis=1)
    ties = (abs(p-truth)<=1e-12).sum(axis=1)
    ranks = np.arange(1,p.shape[1]+1)
    valid = (ahead[:,None]<ranks)&((ahead+ties)[:,None]>=ranks)
    conditional = valid/ties[:,None]
    m = p.shape[1]
    scores = {f"top{k}":float(conditional[:,:k].sum(axis=1).mean()) for k in (1,3,5)}
    uplift=conditional[:,:3].sum(axis=1)-min(3/m,1)
    spread=1.96*uplift.std(ddof=1)/np.sqrt(len(y)) if independent else None
    return dict(**scores,top3_ci_95=[float(uplift.mean()-spread),float(uplift.mean()+spread)] if independent else None,mrr=float((conditional/ranks).sum(axis=1).mean()),log_loss=loss(p,y),
                top3_uplift=scores["top3"]-min(3/m,1))


def fit_pools(validation,vy,families):
    a=np.stack([validation[k] for k in families],axis=1)
    flat=np.log(a).transpose(1,0,2).reshape(len(families),-1).copy()
    flat-=flat.mean(axis=1,keepdims=True)
    norm_ = np.linalg.norm(flat,axis=1)
    correlation=np.divide(flat@flat.T,norm_[:,None]*norm_,out=np.zeros((len(families),len(families))),
                          where=norm_[:,None]*norm_>0)
    np.fill_diagonal(correlation,0)
    reliability=softmax(-25*np.array([loss(validation[k],vy) for k in families]))
    log_weights=reliability/(1+np.maximum(correlation,0).sum(axis=1))
    log_weights/=log_weights.sum()
    def stack_loss(w):
        return loss(softmax(np.einsum('nkm,k->nm',np.log(a),w),axis=1),vy)+.003*(w@w)
    equal=np.full(len(families),1/len(families))
    opt=minimize(stack_loss,equal,bounds=[(0,1)]*len(families),method='SLSQP',
                 constraints={"type":"eq","fun":lambda w:w.sum()-1})
    assert opt.success, opt.message
    return dict(reliability=reliability,log_pool=log_weights,stacking=opt.x)


def add_pools(scores, families, weights, original):
    a=np.stack([scores[k] for k in families],axis=1)
    scores["arithmetic"]=a.mean(axis=1)
    scores["reliability"]=np.einsum('nkm,k->nm',a,weights["reliability"])
    for k in ("log_pool","stacking"):
        scores[k]=softmax(np.einsum('nkm,k->nm',np.log(a),weights[k]),axis=1)
    scores["full_research_ensemble"]=softmax(.5*(np.log(scores["log_pool"])+
                                                  np.log(scores["whole_global_assignment"])),axis=1)
    scores["original_research"]=original
    scores["original_plus_numeric"]=softmax(.5*(np.log(original)+np.log(scores["full_research_ensemble"])),axis=1)


def write(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=lambda v:v.tolist()))


def get_old(batch,model):
    return softmax(np.einsum('nkm,k->nm',np.log(signals(batch,model)),model["pool"]["log_pool"]),axis=1)


def reversal_vectors(data,rows,cols):
    """Full ordered displacement histogram under legal digit reversal."""
    n = rows*cols
    targets=np.arange(1,n+1)
    reverse=np.array([int(str(t)[::-1]) for t in targets])
    legal=(reverse<=n)&(reverse!=targets)
    a,b=targets[legal]-1,reverse[legal]-1
    coords=np.argsort(data,axis=1)
    r,c=np.divmod(coords,cols)
    dr,dc=r[:,b]-r[:,a],c[:,b]-c[:,a]
    return [{"dr":i,"dc":j,"count":int(((dr==i)&(dc==j)).sum()),
             "expected":float(dr.size*(rows-abs(i))*(cols-abs(j))/(n*(n-1)))}
            for i in range(1-rows,rows) for j in range(1-cols,cols) if i or j]


def information(dev,dy,val,vy,indices,position_prob,v_position_prob,threshold,names):
    """Condition on frozen position bins and previously selected related features."""
    result=[]
    duplicate_groups=({"mod_10","same_tail"}, {"mod_9","same_root"}, {"reverse","reverse_same_sum"})
    accepted=[]
    for i in indices:
        equivalent=next((j for j in accepted if names[i][2]==names[j][2] and
                         any({names[i][1],names[j][1]}<=g for g in duplicate_groups)),None)
        xi,vi=dev[...,i],val[...,i]
        pos_bins=np.quantile(position_prob,[.25,.5,.75])
        co=np.digitize(v_position_prob,pos_bins)
        if equivalent is not None:
            co=2*co+(val[...,equivalent]>threshold[equivalent])
        hit=np.arange(val.shape[1])[None,:]==vy[:,None]
        z=vi>threshold[i]
        cmi=0.
        for k in np.unique(co):
            sel=co==k
            joint=np.zeros((2,2))
            np.add.at(joint,(hit[sel].astype(int),z[sel].astype(int)),1)
            joint/=sel.sum()
            base=joint.sum(1)[:,None]*joint.sum(0)
            positive=joint>0
            cmi+=sel.mean()*np.sum(joint[positive]*np.log(joint[positive]/base[positive]))
        previous=[equivalent] if equivalent is not None else []
        design=dev[...,previous+[i]]
        hold=val[...,previous+[i]]
        coef=regression(design,dy,np.arange(design.shape[-1]))
        q=softmax(np.log(v_position_prob)+hold@coef,axis=1)
        baseline=softmax(np.log(v_position_prob)+(hold[...,:-1]@coef[:-1]),axis=1)
        gain=loss(baseline,vy)-loss(q,vy)
        if gain>0 and equivalent is None:
            accepted.append(i)
        result.append(dict(feature=names[i],marginal_mi=empirical_mi(vi,vy,[threshold[i]]),
                           conditional_mi=float(cmi),validation_log_loss_gain=gain,
                           retained=i in accepted))
    return np.asarray(accepted,dtype=int),result


def real_report(root,output,w,lw,g,position,families,pool,chosen):
    history=json.loads((root/"layout_history_research.json").read_text())
    masks=json.loads((root/"frozen_public_masks.json").read_text())
    old=json.loads((root/"frozen_target19_predictions.json").read_text())
    truth={h["ng_group"]:h["full_permutation"] for h in history}
    out={}
    for split in ("validation","fresh"):
        select=[a for a in masks if a["split"]==split and a["hidden"]==10]
        batch=[([x or 0 for x in a["cells"]],19,None) for a in select]
        old_split=[a["scores"]["research_exploratory"] for a in old if a["split"]==split and a["hidden"]==10]
        scores=score_batch(batch,12,10,w,lw,g,position)
        add_pools(scores,families,pool,np.asarray(old_split))
        scores["best_validated_combination"]=scores[chosen]
        write(output/f"real_{split}_frozen.json",dict(public_cases=select,scores=scores))
        y=np.array([[i for i,t in enumerate(a["cells"]) if t is None].index(truth[a["group"]].index(19))
                    for a in select])
        out[split]=dict(groups=sorted({x["group"] for x in select}),metrics={k:evaluate(v,y) for k,v in scores.items()})
    return out


def main(a):
    a.output.mkdir(exist_ok=True,parents=True)
    old=json.loads(a.previous_model.read_text())
    dev,dk,di=read(a.calc,"development")
    val,vk,vi=read(a.calc,"validation")
    assert not dk&vk and di["source_sha"]==vi["source_sha"]==old["source"]
    development=cases(dev,112)
    validation=cases(val,456,target=19)
    dy,vy=(np.array([b[2] for b in batch]) for batch in (development,validation))
    d,v=(feature_batch(batch,8,5) for batch in (development,validation))
    threshold,ds,vs,active,w,gated=fit_scope(d,dy,v,vy)
    names=feature_names(8,5)
    prior=position_prior(dev)
    def candidate_prior(batch):
        return np.stack([prior[t-1,np.flatnonzero(np.asarray(c)==0)] for c,t,_ in batch])
    informative,info=information(d,dy,v,vy,np.flatnonzero(ds["q"]<.05),
                                 candidate_prior(development),candidate_prior(validation),threshold,names)
    active=np.intersect1d(active,informative)
    gated=regression(d,dy,active)
    del d,v
    l=feature_batch(development,8,5,True)
    center=l-l.mean(axis=1,keepdims=True)
    scale=np.maximum(center.std(axis=(0,1)),.03)
    lw=regression(center/scale,dy,np.arange(l.shape[-1]))/scale
    del l,center
    families=tuple(dict.fromkeys(k[0] for k in feature_names(8,5)))
    v_scores=score_batch(validation,8,5,w,lw,gated,prior)
    w_pool=fit_pools(v_scores,vy,families)
    add_pools(v_scores,families,w_pool,get_old(validation,old))
    chosen=min(v_scores,key=lambda k:loss(v_scores[k],vy))
    artifact=a.output/"locked.json"
    write(artifact,dict(weights=w,local_weights=lw,gated_weights=gated,threshold=threshold,
                        selected=active,best=chosen,pools=w_pool,position=prior,
                        development=di["data_sha256"],validation=vi["data_sha256"],information=info))
    print("locked",chosen,flush=True)
    fresh,fk,fi=read(a.calc,"later")
    assert not dk&fk and not vk&fk and fi["source_sha"]==old["source"]
    frozen=cases(fresh,611,target=19)
    fy=np.array([b[2] for b in frozen])
    fs=test(feature_batch(frozen,8,5),fy,threshold)
    table=[{"feature":name,**{phase:{k:(z if isinstance(z,int) else z[i]) for k,z in values.items()}
                              for phase,values in (("development",ds),("validation",vs),("fresh",fs))}}
           for i,name in enumerate(feature_names(8,5))]
    write(a.output/"hypotheses.json",table)
    f_scores=score_batch(frozen,8,5,w,lw,gated,prior)
    add_pools(f_scores,families,w_pool,get_old(frozen,old))
    f_scores["best_validated_combination"]=f_scores[chosen]
    write(a.output/"calc.json",dict(lock_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
          fresh_sha256=fi["data_sha256"],best=chosen,
          validation={k:evaluate(v,vy) for k,v in v_scores.items()},
          fresh={k:evaluate(v,fy,independent=True) for k,v in f_scores.items()}))
    write(a.output/"reversal_vectors.json",{k:reversal_vectors(x,8,5) for k,x in
                                            (("development",dev),("validation",val),("fresh",fresh))})
    request=json.loads(a.run.read_text())["request"]
    board=[x or 0 for x in request["cells"]]
    q=research_scores(board,8,5,19,w,prior)
    raw=score_batch([(board,19,0)],8,5,w,lw,gated,prior)
    add_pools(raw,families,w_pool,get_old([(board,19,0)],old))
    write(a.output/"run78.json",dict(**q,formal=[.1]*10,methods=raw,public_cells=board))
    # Previous real holdout is reused only as an exploratory transport check.
    records=json.loads((a.real/"layout_history_research.json").read_text())
    real_dev=np.asarray([r["full_permutation"] for r in records if r["split"]=="development"])
    write(a.output/"real.json",real_report(a.real,a.output,w,lw,gated,position_prior(real_dev),families,w_pool,chosen))


def supplement(a):
    """Use random targets for family replication and test a small whole-board tree."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from joblib import dump

    dev,dk,di=read(a.calc,"development")
    val,vk,vi=read(a.calc,"validation")
    assert not dk&vk and di["source_sha"]==vi["source_sha"]
    train=cases(dev,112)
    validate=cases(val,456)
    d,v=(feature_batch(b,8,5) for b in (train,validate))
    dy,vy=(np.asarray([x[2] for x in b]) for b in (train,validate))
    threshold=np.median(d.reshape(-1,d.shape[-1]),axis=0)
    ds,vs=test(d,dy,threshold),test(v,vy,threshold)
    def embedding(x, batch):
        target=np.asarray([t for _,t,_ in batch])[:,None]/40
        centers=x-x.mean(axis=1,keepdims=True)
        return np.concatenate((centers,np.broadcast_to(target[:,:,None],(*x.shape[:2],1))),axis=-1)
    tree=HistGradientBoostingClassifier(max_iter=25,max_leaf_nodes=7,max_bins=32,
                                        l2_regularization=20,random_state=20261201)
    tr=embedding(d,train)
    tree.fit(tr.reshape(-1,tr.shape[-1]),(np.arange(10)==dy[:,None]).ravel())
    def score(x,b):
        z=embedding(x,b)
        return softmax(tree.decision_function(z.reshape(-1,z.shape[-1])).reshape(-1,10),axis=1)
    target_val=cases(val,456,target=19)
    v19=evaluate(score(feature_batch(target_val,8,5),target_val),
                 np.asarray([x[2] for x in target_val]))
    a.output.mkdir(exist_ok=True,parents=True)
    dump(tree,a.output/"tree_locked.joblib")
    write(a.output/"supplement_locked.json",dict(threshold=threshold,validation_tree_target19=v19,
          development_sha256=di["data_sha256"],validation_sha256=vi["data_sha256"]))
    fresh,fk,fi=read(a.calc,"later")
    assert not fk&(dk|vk) and fi["source_sha"]==di["source_sha"]
    generic=cases(fresh,611)
    gen_y=np.asarray([x[2] for x in generic])
    gf=test(feature_batch(generic,8,5),gen_y,threshold)
    names=feature_names(8,5)
    write(a.output/"random_target_hypotheses.json",[
        {"feature":name,**{phase:{k:(z if isinstance(z,int) else z[i]) for k,z in values.items()}
                            for phase,values in (("development",ds),("validation",vs),("fresh",gf))}}
        for i,name in enumerate(names)])
    target_fresh=cases(fresh,611,target=19)
    fresh_eval=evaluate(score(feature_batch(target_fresh,8,5),target_fresh),
                        np.asarray([x[2] for x in target_fresh]),independent=True)
    write(a.output/"tree.json",dict(validation=v19,fresh=fresh_eval,n=len(target_fresh)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("calc","previous-model","real","run","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--supplement",action="store_true")
    args=p.parse_args()
    (supplement if args.supplement else main)(args)
