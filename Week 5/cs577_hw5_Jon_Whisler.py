
# CS 577 Data Science with Python
# HW5
# Jon Whisler

import numpy as np


# Each node is a tuple of class counts, e.g. (60, 40) is 60 blue and 40 red
def misclassification(counts):
    p = np.array(counts) / sum(counts)
    return 1 - p.max()


def gini(counts):
    p = np.array(counts) / sum(counts)
    return 1 - np.sum(p ** 2)


def entropy(counts):
    p = np.array(counts) / sum(counts)
    p = p[p > 0]  # 0 * log(0) is taken as 0
    return -np.sum(p * np.log2(p))


# Parent impurity minus the children's impurity, each child weighted by its share of the samples
def impurity_change(metric, parent, children):
    n = sum(parent)
    weighted = sum(sum(child) / n * metric(child) for child in children)
    return metric(parent) - weighted


def report(parent, children):
    for metric in (misclassification, gini, entropy):
        print(f"{metric.__name__:>18}: parent {metric(parent):.4f}, "
              f"children {[round(metric(c), 4) for c in children]}, "
              f"change {impurity_change(metric, parent, children):.4f}")


# 1. Impurity metrics
splits = {
    "a": [(35, 5), (25, 35)],
    "b": [(40, 10), (20, 30)],
    "c": [(45, 25), (15, 15)],
}
for name, children in splits.items():
    print(f"\n========== 1{name} ==========")
    report((60, 40), children)
