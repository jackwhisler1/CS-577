# CS 577 Data Science with Python
# HW1
# Jon Whisler


# 1. List and dictionary comprehension

# 1a.
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
nums_squared = [e**2 for e in numbers]
print(nums_squared)

# 1b. Title casing capitalizes the first letter of each word and lowercases the rest.
fruits = ['green apple', 'banana', 'cherry', 'date']
fruits_titled = [e.title() for e in fruits]
print(fruits_titled)

# 1c.
# ord('a') is 97, so subtracting 96 maps 'a' -> 1, 'b' -> 2, 'c' -> 3.
nested_dictionary = {outer_key: {inner_key: outer_key * (ord(inner_key) - 96)
                                 for inner_key in 'abc'}
                     for outer_key in range(1, 4)}
print(nested_dictionary)

# 2. Anonymous functions and applications

# 2a.
# int(e, 2) reads the string e as a base-2 (binary) number.
def binary_to_decimal(binaries):
    return list(map(lambda e: int(e, 2), binaries))

binaries = ['1010', '1111', '0001', '100000']
print(binary_to_decimal(binaries))

# 2b.
words = ['level', 'world', 'deified', 'python', 'radar']
palindromes = list(filter(lambda e: e == e[::-1], words))
print(palindromes)

# 2c.
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
even_squares = list(map(lambda e: e**2, filter(lambda n: n % 2 == 0, numbers)))
print(even_squares)

# 2d.


# 3. File I/O, functions and built-in functions

# 3a.

# 3b.

# 3c.

# 3d.

# 3e.


# 4. Object Oriented Programming

# 4a.

# 4b.

# 4c.

# 4d.
