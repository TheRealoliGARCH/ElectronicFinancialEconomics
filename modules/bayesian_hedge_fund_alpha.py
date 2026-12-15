"""Conjugate Bayesian alpha conditional on a known factor loading."""
import math
def alpha_posterior(excess_returns, factor_returns, beta, prior_mean=0., prior_var=1., noise_var=1.):
    if len(excess_returns)!=len(factor_returns) or min(prior_var,noise_var)<=0:
        raise ValueError("invalid data or variance")
    residuals=[r-beta*f for r,f in zip(excess_returns,factor_returns)]
    v=1/(1/prior_var+len(residuals)/noise_var)
    return v*(prior_mean/prior_var+sum(residuals)/noise_var),v
if __name__ == "__main__":
    m,v=alpha_posterior([2.,3.],[1.,2.],1.)
    assert math.isclose(m,2/3) and math.isclose(v,1/3)
    print(m,v)
