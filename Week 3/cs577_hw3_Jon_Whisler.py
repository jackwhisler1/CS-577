
# CS 577 Data Science with Python
# HW3
# Jon Whisler

import pandas as pd


# 1. Pandas practice

# 1.1 Read the hotel bookings and show the first 4 rows
print("========== 1.1 ==========")
df = pd.read_csv("pandas_questions/hotel_booking_data.csv")
print(df.head(4))

# 1.2 Size of the data set and its features
print("\n========== 1.2 ==========")
print(f"This DataFrame has {df.shape[0]} rows and {df.shape[1]} columns")
print(df.columns)

# 1.3 Missing data and the column with the most of it
print("\n========== 1.3 ==========")
print(df.isnull().any().any())
print(df.isnull().sum().idxmax())

# 1.4 Non-null count and data type of each column
print("\n========== 1.4 ==========")
df.info()
