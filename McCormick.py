import torch


def sekante(x, f, a, b):
    if a == b:
        return f(a)

    return f(a) + (f(b) - f(a)) / (b - a) * (x - a)


def conv_relax(x, f, a, b):
    return f(x), sekante(x, f, a, b)


def conc_relax(x, f, a, b):
    return sekante(x, f, a, b), f(x)

def med(x,y,z):
    min = torch.minimum(x, y)
    max = torch.maximum(x, y)
    return torch.maximum(min, torch.minimum(max, z))

#def mccormick_relax():