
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
        child_values = ", ".join(f"{metric(c):.4f}" for c in children)
        print(f"{metric.__name__:>18}: parent {metric(parent):.4f}, children {child_values}, "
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


# 2. More impurity metrics: 4 labels, counts are (y=0, y=1, y=2, y=3)
print("\n========== 2 ==========")
report((25, 25, 25, 25), [(0, 20, 10, 10), (25, 5, 15, 15)])


# 3. Gini index
# The class form is L_Gini = sum over i of p_i * (1 - p_i).
# Expanding gives sum(p_i) - sum(p_i^2), and the proportions of all classes add to 1,
# so L_Gini = 1 - sum(p_i^2). Yes, the two expressions are the same.
print("\n========== 3 ==========")
p = np.array([0.6, 0.4])
print(f"sum p(1 - p): {np.sum(p * (1 - p)):.4f}, 1 - sum p^2: {1 - np.sum(p ** 2):.4f}")
