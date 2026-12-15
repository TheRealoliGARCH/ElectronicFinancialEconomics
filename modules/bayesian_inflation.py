"""Normal-normal inflation estimation; synthetic observations, not empirical evidence."""
import math
def posterior(values, prior_mean, prior_var, noise_var):
    if min(prior_var, noise_var) <= 0:
        raise ValueError("variances must be positive")
    precision = 1/prior_var + len(values)/noise_var
    return (prior_mean/prior_var + sum(values)/noise_var)/precision, 1/precision
if __name__ == "__main__":
    m,v = posterior([2.,4.],3.,1.,1.)
    assert math.isclose(m,3.) and math.isclose(v,1/3)
    print(m,v)
