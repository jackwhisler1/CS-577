# CS 577 Data Science with Python
# HW1
# Jon Whisler

import string


# 1. List and dictionary comprehension

# 1a. Squares of all elements of numbers using a list comprehension
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
nums_squared = [e**2 for e in numbers]
print(nums_squared)

# 1b. Title case each element of fruits using a list comprehension
# Title casing capitalizes the first letter of each word and lowercases the rest.
fruits = ['green apple', 'banana', 'cherry', 'date']
fruits_titled = [e.title() for e in fruits]
print(fruits_titled)

# 1c. nested_dictionary of outer key x inner letter value using a dictionary comprehension
# ord('a') is 97, so subtracting 96 maps 'a' -> 1, 'b' -> 2, 'c' -> 3.
nested_dictionary = {outer_key: {inner_key: outer_key * (ord(inner_key) - 96)
                                 for inner_key in 'abc'}
                     for outer_key in range(1, 4)}
print(nested_dictionary)

# 2. Anonymous functions and applications

# 2a. Convert binary strings to decimal values using map()
# int(e, 2) reads the string e as a base-2 (binary) number.
def binary_to_decimal(binaries):
    return list(map(lambda e: int(e, 2), binaries))

binaries = ['1010', '1111', '0001', '100000']
print(binary_to_decimal(binaries))

# 2b. Keep only palindromes using filter()
words = ['level', 'world', 'deified', 'python', 'radar']
palindromes = list(filter(lambda e: e == e[::-1], words))
print(palindromes)

# 2c. Squares of even numbers in one line using map() and filter()
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
even_squares = list(map(lambda e: e**2, filter(lambda n: n % 2 == 0, numbers)))
print(even_squares)

# 2d. Keep only prime numbers using filter()
# A prime is greater than 1 and divisible only by 1 and itself.
# Checking factors up to sqrt(num) is enough: any larger factor pairs with a smaller one already checked.
def is_prime(num):
    if num < 2:
        return False
    factor = 2
    while factor <= num ** 0.5:
        if num % factor == 0:
            return False
        factor += 1
    return True

candidates = range(1, 30)
primes = list(filter(is_prime, candidates))
print(primes)


# 3. File I/O, functions and built-in functions

# 3a. Open gettysburg.txt for reading
with open('gettysburg.txt') as f:
    speech_str = f.read()

# 3b. speech_to_list() using split() and extend(), stored in speech_list
# split() with no argument splits on any whitespace, so double spaces don't create empty strings.
def speech_to_list(contents):
    speech_words = []
    speech_words.extend(contents.split())
    return speech_words

speech_list = speech_to_list(speech_str)
print(speech_list)

# 3c. Length of speech_list
print(len(speech_list))

# 3d. speech_to_list_better() using append() to skip '--', stored in speech_list_better
def speech_to_list_better(contents):
    words = []
    for e in contents:
        if e != '--':
            words.append(e)
    return words

speech_list_better = speech_to_list_better(speech_list)
print(len(speech_list_better))

# 3e. unique_words() ignoring capitalization and surrounding punctuation, stored in speech_list_unique
def unique_words(contents):
    words = []
    for e in contents:
        # Lowercase, then remove punctuation from both ends only (inner hyphens stay).
        word = e.lower().strip(string.punctuation)
        if word not in words:
            words.append(word)
    return words

speech_list_unique = unique_words(speech_list_better)
print(len(speech_list_unique))

# 4. Object Oriented Programming

# 4a. Vector class with dimension and coordinates (defaults 2 and [0.0, 0.0])
class Vector:
    def __init__(self, dimension=2, coordinates=None):
        # A None default avoids every Vector() sharing one mutable [0.0, 0.0] list.
        if coordinates is None:
            coordinates = [0.0, 0.0]
        if len(coordinates) != dimension:
            raise ValueError(f"Expected {dimension} coordinates, got {len(coordinates)}")
        self.dimension = dimension
        self.coordinates = coordinates

    # 4b. distance() and vector_sum() methods
    def distance(self, y):
        self._require_same_dimension(y)
        return sum((a - b) ** 2 for a, b in zip(self.coordinates, y.coordinates)) ** 0.5

    def vector_sum(self, y):
        self._require_same_dimension(y)
        return Vector(self.dimension, [a + b for a, b in zip(self.coordinates, y.coordinates)])

    def _require_same_dimension(self, y):
        if self.dimension != y.dimension:
            raise ValueError(f"Dimension mismatch: {self.dimension} vs {y.dimension}")

    # 4c. __str__() method that prints the coordinates
    # __str__ returns the string used when the object is passed to print() or str().
    def __str__(self):
        return str(self.coordinates)


# 4d. Distance of x from the origin, length of z = x + y, and z's coordinates
x = Vector(5, [1.0, -1.0, 3.0, 5.0, -2.2])
y = Vector(5, [0.0, 0.0, 0.0, 0.0, 0.0])   # the origin in 5 dimensions
print(x.distance(y))

# The length of z is its distance from the origin.
z = x.vector_sum(y)
print(z.distance(y))

# print() calls __str__, so z's coordinates print without accessing its attributes.
print(z)
