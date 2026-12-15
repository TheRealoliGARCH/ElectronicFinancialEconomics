"""Explicit numerical states; missing is distinct from undefined."""
import math
def classify(value):
    if value is None: return "null"
    if math.isnan(value): return "indeterminate"
    if math.isinf(value): return "+infinity" if value>0 else "-infinity"
    return "zero" if value==0 else ("positive" if value>0 else "negative")
if __name__ == "__main__":
    assert [classify(x) for x in [None,float("nan"),0,1,-1,float("inf"),-float("inf")]] == ["null","indeterminate","zero","positive","negative","+infinity","-infinity"]
