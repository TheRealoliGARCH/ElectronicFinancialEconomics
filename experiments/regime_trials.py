"""First-stage three-regime synthetic validation, with independent holdout."""
import argparse
import random
import statistics
from batched_runner import run_batched
from ablation import posterior, assess, classify, alpha_posterior, hedge, estimate

REGIMES = {"low": 0.7, "medium": 1.0, "high": 2.0}

def rows(seed, n, noise):
    rng = random.Random(seed)
    for _ in range(n):
        latent, factor = rng.gauss(0,1), rng.gauss(0,1)
        y = latent + .4*factor + rng.gauss(0,.3)
        obs = [latent+rng.gauss(0,noise) for _ in range(5)]
        valid = rng.random() > .15
        raw = latent+rng.gauss(0,1) if valid else None
        m,_ = posterior(obs,0,1,1)
        p,status = assess(obs[0],0,valid)
        # Separate observations for alpha, rather than duplicating inflation inputs.
        a,_ = alpha_posterior([latent+factor+rng.gauss(0,noise) for _ in range(5)], [factor]*5,1)
        h,_ = hedge(obs[1],0,1,0,0,1)
        yield [m, 2*p-1 if status=="consistent" else 0,
               raw if classify(raw) not in ("null","indeterminate") else 0,
               a,-h,estimate(obs,obs[0],1)], y

def fit(data):
    base = statistics.mean(y for _,y in data)
    models = []
    for i in range(6):
        x = [f[i] for f,_ in data]
        mu = statistics.mean(x)
        den = sum((z-mu)**2 for z in x)
        slope = sum((z-mu)*(y-base) for z,(_,y) in zip(x,data))/den if den else 0
        models.append((mu,slope))
    return base, models

def mse(data, fitted, mask):
    base, models = fitted
    ids = [i for i in range(6) if mask & (1<<i)]
    return statistics.mean((base + (sum((f[i]-models[i][0])*models[i][1] for i in ids)/len(ids) if ids else 0)-y)**2 for f,y in data)

def cases(reps):
    for rep in range(reps):
        for regime in REGIMES:
            for mask in range(64):
                yield {"case_id": f"v1:{rep}:{regime}:{mask}", "rep":rep,"regime":regime,"mask":mask}

def evaluate(case):
    seed = 10000 + 12*case["rep"]
    noise = REGIMES[case["regime"]]
    model = fit(list(rows(seed,500,noise)))
    selection = list(rows(seed+1,300,noise))
    holdout = list(rows(seed+2,300,noise))
    mask = case["mask"]
    return {"selection_mse":mse(selection,model,mask), "holdout_mse":mse(holdout,model,mask)}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--replications",type=int,default=100)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--sleep",type=float,default=2)
    p.add_argument("--output",default="regime-trials-v1.jsonl")
    args=p.parse_args()
    if args.replications < 1:
        p.error("replications must be positive")
    run_batched(cases(args.replications),evaluate,args.output,args.batch_size,args.sleep)
