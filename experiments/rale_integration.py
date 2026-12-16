"""Single-bank RALE benchmark: fixed, oracle-regime and inferred-regime policies."""
import argparse
import hashlib
import math
import random
import statistics
import sys
from pathlib import Path
from batched_runner import run_batched
from regime_trials import fit, mse
from ablation import posterior, assess, classify, alpha_posterior, hedge, estimate

SOLVER_SHA = "0cc52e22943b1d3922948ea8e6e88699a36a0c04"
NOISE = (.007, .015, .035)
MASKS = range(64)

def load_solver(root):
    path = Path(root).resolve() / "rale_solvers.py"
    data = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    if blob != SOLVER_SHA:
        raise ValueError("RALE solver differs from reviewed blob")
    sys.path.insert(0, str(path.parent))
    from rale_solvers import rale_bisection
    return rale_bisection

def samples(seed, n, solver):
    rng = random.Random(seed)
    for _ in range(n):
        regime = rng.randrange(3)
        reserve = rng.uniform(.25,.55)
        next_reserve = min(.8,max(.1,reserve+rng.gauss(0,NOISE[regime])))
        state, diag = solver(R=next_reserve,E0=.05,t=1.)
        if not diag.converged or abs(state.A-state.L-state.E)>1e-7:
            raise RuntimeError("invalid RALE state")
        obs = [reserve+rng.gauss(0,NOISE[regime]) for _ in range(5)]
        factor = rng.gauss(0,.01)
        valid = rng.random()>.15
        raw = reserve+rng.gauss(0,.015) if valid else None
        m,_ = posterior(obs,.4,.03,.001)
        p,status = assess((obs[0]-.4)*10,0,valid)
        a,_ = alpha_posterior([reserve+factor+rng.gauss(0,NOISE[regime]) for _ in range(5)], [factor]*5,1,prior_mean=.4,prior_var=.03,noise_var=.001)
        h,_ = hedge(obs[1],0,1,0,0,1)
        features = [m,2*p-1 if status=="consistent" else 0,
                    raw if classify(raw) not in ("null","indeterminate") else 0,
                    a,-h,estimate(obs,obs[0],.02)]
        yield regime, statistics.stdev(obs), features, state.A

def pairs(rows):
    return [(f,y) for _,_,f,y in rows]

def best(rows, model):
    return min(MASKS,key=lambda mask:mse(pairs(rows),model,mask))

def evaluate(rep, solver):
    seed = 900000+3*rep
    train, select, test = [list(samples(seed+i,n,solver)) for i,n in enumerate((600,600,600))]
    model = fit(pairs(train))
    # Learn noise classifier from training observations only.
    centers = [statistics.mean(s for r,s,_,_ in train if r==j) for j in range(3)]
    def infer(row):
        return min(range(3),key=lambda j:abs(row[1]-centers[j]))
    fixed = best(select,model)
    oracle = [best([x for x in select if x[0]==j],model) for j in range(3)]
    inferred = []
    for j in range(3):
        group = [x for x in select if infer(x)==j]
        inferred.append(best(group,model) if group else fixed)
    def loss(policy):
        return statistics.mean(mse([(x[2],x[3])],model,policy(x)) for x in test)
    return {"fixed_mask":fixed,"oracle_masks":oracle,"inferred_masks":inferred,
            "fixed_mse":loss(lambda x:fixed),
            "oracle_regime_mse":loss(lambda x:oracle[x[0]]),
            "inferred_regime_mse":loss(lambda x:inferred[infer(x)]),
            "regime_accuracy":statistics.mean(infer(x)==x[0] for x in test)}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--rale-root",required=True)
    p.add_argument("--replications",type=int,default=1)
    p.add_argument("--batch-size",type=int,default=1)
    p.add_argument("--sleep",type=float,default=2)
    p.add_argument("--output",default="rale-pilot-v1.jsonl")
    args=p.parse_args()
    if args.replications<1: p.error("positive replications required")
    solver=load_solver(args.rale_root)
    run_batched(({"case_id":f"rale-v1:{i}","rep":i} for i in range(args.replications)),
                lambda case:evaluate(case["rep"],solver),args.output,args.batch_size,args.sleep)
