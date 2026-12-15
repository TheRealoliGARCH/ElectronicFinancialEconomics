"""Synthetic forecasting ablation, not empirical financial validation."""
import itertools, json, math, random, statistics, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from modules.bayesian_inflation import posterior
from modules.spectral_bayesian_inference import assess
from modules.complete_computables import classify
from modules.bayesian_hedge_fund_alpha import alpha_posterior
from modules.robust_financial_control import hedge
from modules.sinc_sandwich_estimation import estimate

NAMES=["inflation","structural","computables","alpha","control","sinc"]
def rows(seed, n, stress=False):
    rng=random.Random(seed)
    for _ in range(n):
        latent=rng.gauss(0,1)
        factor=rng.gauss(0,1)
        y=latent+.4*factor+rng.gauss(0,.3)
        obs=[latent+rng.gauss(0,2 if stress else 1) for _ in range(5)]
        valid=rng.random()>.15
        raw=latent+rng.gauss(0,1) if valid else None
        m,_=posterior(obs,0,1,1)
        p,status=assess(obs[0],0,valid)
        a,_=alpha_posterior([x+factor for x in obs],[factor]*5,1)
        h,_=hedge(obs[1],0,1,0,0,1)
        features=[m,(2*p-1) if status=="consistent" else 0,
                  raw if classify(raw) not in ("null","indeterminate") else 0,
                  a,-h,estimate(obs,obs[0],1)]
        yield features,y

def evaluate(train,test):
    # Fit one univariate affine calibration per module on training data only.
    models=[]
    baseline=statistics.mean(y for _,y in train)
    for i in range(6):
        x=[f[i] for f,_ in train]; mu=statistics.mean(x)
        den=sum((z-mu)**2 for z in x)
        slope=sum((z-mu)*(y-baseline) for z,(_,y) in zip(x,train))/den if den else 0
        models.append((mu,slope))
    scores={}
    for mask in range(64):
        ids=[i for i in range(6) if mask & (1<<i)]
        errors=[]
        for f,y in test:
            pred=baseline+statistics.mean((f[i]-models[i][0])*models[i][1] for i in ids) if ids else baseline
            errors.append((pred-y)**2)
        scores[mask]=-statistics.mean(errors)
    phi=[]
    for i in range(6):
        total=0
        for mask in range(64):
            if mask & (1<<i): continue
            k=mask.bit_count()
            total+=math.factorial(k)*math.factorial(5-k)/math.factorial(6)*(scores[mask|(1<<i)]-scores[mask])
        phi.append(total)
    assert len(scores)==64
    assert math.isclose(sum(phi),scores[63]-scores[0],abs_tol=1e-10)
    return {"mse":{str(k):-v for k,v in scores.items()},"shapley_negative_mse":dict(zip(NAMES,phi))}

if __name__=="__main__":
    train=list(rows(42,500))
    report={"modules":NAMES,"normal":evaluate(train,list(rows(43,300))),
            "stress":evaluate(train,list(rows(44,300,True)))}
    print(json.dumps(report,indent=2))
