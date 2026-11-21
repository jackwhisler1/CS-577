
# CS 577 Data Science with Python
# HW3
# Jon Whisler

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split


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


# 2. Seaborn
apps = pd.read_csv("seaborn_questions/application_record.csv")

# 2.1 Days employed vs age for people who are employed
# alpha sets marker opacity, so dense regions show up darker
# linewidth is the marker edge width, 0 removes the outline
employed = apps[apps["DAYS_EMPLOYED"] < 0]
plt.figure(figsize=(12, 8))
sns.scatterplot(x=-employed["DAYS_BIRTH"], y=-employed["DAYS_EMPLOYED"], alpha=0.01, linewidth=0)
plt.show()

# 2.2 Age distribution; DAYS_BIRTH counts backwards from today, so age is the negated value in years
age = -apps["DAYS_BIRTH"] / 365
plt.figure(figsize=(8, 4))
sns.histplot(age, bins=45, color="red", alpha=0.4, edgecolor="black", linewidth=2)
plt.xlabel("Age in Years")
plt.show()

# 2.3 Income by family status for the bottom half of earners
bottom_half = apps[apps["AMT_INCOME_TOTAL"] <= apps["AMT_INCOME_TOTAL"].median()]
status_order = ["Married", "Civil marriage", "Widow", "Single / not married", "Separated"]
plt.figure(figsize=(12, 5))
sns.boxplot(data=bottom_half, x="NAME_FAMILY_STATUS", y="AMT_INCOME_TOTAL", hue="FLAG_OWN_REALTY",
            order=status_order, hue_order=["N", "Y"])
plt.title("Income Totals per Family Status for Bottom Half of Earners")
plt.legend(title="FLAG_OWN_REALTY", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.show()

# 2.4 Correlation heatmap; FLAG_MOBIL is constant so its correlations are NaN
# cmap='viridis' gives this colormap
plt.figure(figsize=(8, 8))
sns.heatmap(apps.drop(columns="FLAG_MOBIL").corr(numeric_only=True), cmap="viridis")
plt.show()


# 3. Scikit-Learn: California housing

# 3.1 Load the data as a DataFrame; .frame holds the features and the MedHouseVal label together
housing = fetch_california_housing(as_frame=True).frame

# 3.2 Initial exploration
print("\n========== 3.2.1 ==========")
print(housing.head(3))

print("\n========== 3.2.2 ==========")
print(housing.columns)

print("\n========== 3.2.3 ==========")
housing.info()

print("\n========== 3.2.4 ==========")
print(housing[["Latitude", "Longitude"]].nunique())

# 3.2.5 Append ocean_proximity as a new column (axis=1) and map it to integers
print("\n========== 3.2.5 ==========")
prox = pd.read_csv("scikit_learn_california_housing_questions/Ocean_Proximity.csv", index_col=0)
housing = pd.concat([housing, prox], axis=1)
keys = housing["ocean_proximity"].unique()
values = range(len(keys))
proximity_map = {keys[i]: values[i] for i in range(len(keys))}
housing["proximity_numerical"] = housing["ocean_proximity"].map(proximity_map)
print(housing.head())

# 3.2.6 Mean house value by ocean proximity
# Inland is far lower, coastal categories are close, island is highest but only 5 rows
plt.figure(figsize=(8, 5))
sns.barplot(data=housing, x="ocean_proximity", y="MedHouseVal")
plt.show()

# 3.2.7 House value rises with income; the flat line at 5 is the $500k cap in the data
sns.jointplot(data=housing, x="MedInc", y="MedHouseVal", kind="hex", color="orange", height=7.5)
plt.show()

# 3.2.8 Numeric columns only
print("\n========== 3.2.8 ==========")
numeric_df = housing.select_dtypes(include="number")
numeric_df.info()

# 3.3 Linear regression
print("\n========== 3.3 ==========")
X = numeric_df.drop(columns="MedHouseVal")
y = numeric_df["MedHouseVal"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(f"MAE:  {mean_absolute_error(y_test, y_pred):.4f}")
print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.4f}")

# 3.4 Test labels vs predictions
plt.figure(figsize=(5, 5))
sns.scatterplot(x=y_test, y=y_pred)
plt.xlim(0, 5.1)
plt.ylim(0, 5.1)
plt.ylabel("Predicted house prices")
plt.show()
