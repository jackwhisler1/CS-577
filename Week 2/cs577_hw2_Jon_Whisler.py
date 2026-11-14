# CS 577 Data Science with Python
# HW2
# Jon Whisler

import time

import numpy as np
from tqdm import tqdm


# 1. NumPy practice

# 1a. Integers 0-24 reshaped into a (5, 5) matrix
print("========== 1a ==========")
# note - "0 to 25" has to stop at 24: 25 values fill a 5x5 matrix, and arange excludes the stop value
np_array1 = np.arange(25).reshape(5, 5)
print(np_array1)

# 1b. 25 equally spaced numbers from 5.0 to 10.0, both endpoints included
print("\n========== 1b ==========")
np_array2 = np.linspace(5.0, 10.0, 25)
print(np_array2)


# matrix_round() returns a same-shape copy with every entry rounded to precision decimals.
def matrix_round(arr, precision):
    return np.round(arr, precision)


print(matrix_round(np_array2, 3))

# 1c. Inverse of V, then V^-1 V and V V^-1, all to 3 decimal places
print("\n========== 1c ==========")
V = np.array([[1, 1, 1, 1, 1],
              [1, 2, 4, 8, 16],
              [1, 3, 9, 27, 81],
              [1, 4, 16, 64, 256],
              [1, 5, 25, 125, 625]])
V_inv = np.linalg.inv(V)

# Floating-point error leaves tiny negatives that round to -0.0; adding 0.0 turns them into 0.0.
print(matrix_round(V_inv, 3) + 0.0)
print(matrix_round(V_inv @ V, 3) + 0.0)
print(matrix_round(V @ V_inv, 3) + 0.0)

# Both products are the identity matrix, which NumPy generates with np.eye(n).
print(np.allclose(V_inv @ V, np.eye(5)))


# 2. Speeding up matrix multiplication using NumPy

# 2a. Multiply two n x n matrices with nested for loops; tqdm shows progress row by row
# Each entry C[i][j] is the dot product of row i of A and column j of B.
def loop_matmul(A, B):
    n = len(A)
    C = [[0.0] * n for _ in range(n)]
    for i in tqdm(range(n), leave=False, position=1):
        for j in range(n):
            total = 0.0
            for k in range(n):
                total += A[i][k] * B[k][j]
            C[i][j] = total
    return C


# 2b-2d. Time both methods on the same 30 random pairs with time.time()
print("\n========== 2b-2d ==========")
# The loop version gets plain lists, which index faster than NumPy arrays one element at a time.
n, trials = 700, 30
loop_times, numpy_times = [], []
for trial in tqdm(range(trials), desc="Trials"):
    A, B = np.random.rand(n, n), np.random.rand(n, n)

    start = time.time()
    C_loop = loop_matmul(A.tolist(), B.tolist())
    loop_times.append(time.time() - start)

    start = time.time()
    C_numpy = np.dot(A, B)
    numpy_times.append(time.time() - start)

    # Check once that the loop result matches NumPy
    if trial == 0:
        tqdm.write(f"Loop result matches np.dot(): {np.allclose(C_loop, C_numpy)}")

# 2c. Average loop time
print("\n========== 2c ==========")
loop_avg = np.mean(loop_times)
print(f"Average time with nested loops: {loop_avg:.3f} s")

# 2d. Average NumPy time
print("\n========== 2d ==========")
numpy_avg = np.mean(numpy_times)
print(f"Average time with np.dot(): {numpy_avg:.6f} s")

# 2e. Speedup from NumPy
print("\n========== 2e ==========")
# np.dot() runs compiled, optimized BLAS code instead of interpreting each multiply-add in Python.
print(f"Speedup with NumPy: {loop_avg / numpy_avg:,.0f}x")


# 3. MatplotLib
# Answered in matplotlib_questions_Part1.ipynb and matplotLib_questions_Part2.ipynb
