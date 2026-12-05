from math import exp, log

def logsum(values):
    peak=max(values)
    return peak+log(sum(exp(v-peak) for v in values))
