# CS 577 Data Science with Python
# HW2
# Jon Whisler

import numpy as np


# 1. NumPy practice

# 1a. Integers 0-24 reshaped into a (5, 5) matrix
# "0 to 25" has to stop at 24: 25 values fill a 5x5 matrix, and arange excludes the stop value.
np_array1 = np.arange(25).reshape(5, 5)
print(np_array1)

# 1b. 25 equally spaced numbers from 5.0 to 10.0, both endpoints included
np_array2 = np.linspace(5.0, 10.0, 25)
print(np_array2)


# matrix_round() returns a same-shape copy with every entry rounded to precision decimals.
def matrix_round(arr, precision):
    return np.round(arr, precision)


print(matrix_round(np_array2, 3))

# 1c. Inverse of V, then V^-1 V and V V^-1, all to 3 decimal places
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

# 2a. Multiply two 700 x 700 matrices with nested for loops, with a tqdm progress bar

# 2b. Time one multiplication with time.time()

# 2c. Average loop time over 30 random pairs of matrices

# 2d. Same procedure using np.dot()

# 2e. Speedup from NumPy


# 3. MatplotLib
# Answered in matplotlib_questions_Part1.ipynb and matplotLib_questions_Part2.ipynb
