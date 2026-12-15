"""Nonnegative squared-sinc weighted mean; not a validated Bayesian estimator."""
import math
def sinc(x): return 1. if x==0 else math.sin(x)/x
def estimate(values, observation, bandwidth):
    if bandwidth<=0 or not values: raise ValueError("positive bandwidth and nonempty data required")
    weights=[sinc((x-observation)/bandwidth)**2 for x in values]
    total=sum(weights)
    if total<=1e-28: raise ValueError("insufficient weight")
    return sum(x*w for x,w in zip(values,weights))/total
if __name__ == "__main__":
    assert math.isclose(estimate([-1.,0.,1.],0.,1.),0.)
    print(estimate([-1.,0.,1.],0.,1.))
