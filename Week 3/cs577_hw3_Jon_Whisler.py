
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

# 1.5 Drop the company column
df = df.drop(columns="company")

# 1.6 Top 5 country codes
print("\n========== 1.6 ==========")
print(df["country"].value_counts().head(5))

# 1.7 Mean adr
print("\n========== 1.7 ==========")
print(round(df["adr"].mean(), 2))

# 1.8 Mean nights per stay
print("\n========== 1.8 ==========")
nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
print(round(nights.mean(), 2))

# 1.9 Mean total cost per stay
print("\n========== 1.9 ==========")
print(round((df["adr"] * nights).mean(), 2))

# 1.10 Names and emails of guests with exactly 5 special requests
print("\n========== 1.10 ==========")
print(df[df["total_of_special_requests"] == 5][["name", "email"]])

# 1.11 Top 5 last names, where a trailing title like MD counts as the last name
print("\n========== 1.11 ==========")
print(df["name"].str.split().str[-1].value_counts().head(5))

# 1.12 Arrivals on days 1-15 of the month
print("\n========== 1.12 ==========")
print(df["arrival_date_day_of_month"].between(1, 15).sum())
