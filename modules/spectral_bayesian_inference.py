"""Toy structural validation: predictive scores are not provenance."""
import math
def logit_probability(score):
    return 1/(1+math.exp(-score)) if score>=0 else math.exp(score)/(1+math.exp(score))
def assess(score, accounting_residual, provenance_verified, tolerance=1e-8):
    if tolerance < 0: raise ValueError("negative tolerance")
    status = "indeterminate" if not provenance_verified else ("inconsistent" if abs(accounting_residual)>tolerance else "consistent")
    return logit_probability(score), status
if __name__ == "__main__":
    assert assess(0,0,False)==(.5,"indeterminate")
    assert assess(0,1,True)==(.5,"inconsistent")
    print(assess(0,0,True))
