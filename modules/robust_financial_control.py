"""Local delta-gamma hedge with two instruments; no live trading."""
import math
def hedge(delta,gamma,d1,g1,d2,g2):
    det=d1*g2-d2*g1
    scale=max(abs(d1*g2),abs(d2*g1))
    if scale==0 or abs(det)<=1e-10*scale: raise ValueError("singular or near-singular hedge")
    return (-delta*g2+d2*gamma)/det,(g1*delta-d1*gamma)/det
if __name__ == "__main__":
    a,b=hedge(3,4,1,0,0,1)
    assert (a,b)==(-3,-4)
    print(a,b)
