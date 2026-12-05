
# CS 577 Data Science with Python
# HW4
# Jon Whisler

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import ElasticNet, ElasticNetCV, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# 1. ElasticNet: wine quality

# 1.1 The UCI file is semicolon separated, so sep=";" is required
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
wine = pd.read_csv(url, sep=";")
print("========== 1.1 ==========")
print(wine.head(10))

# 1.2 Summary statistics and missing values
print("\n========== 1.2 ==========")
print(wine.describe())
print(f"Missing values: {wine.isnull().sum().sum()}")
print(f"Mean citric acid: {wine['citric acid'].mean():.4f}")
print(f"Q3 total sulfur dioxide: {wine['total sulfur dioxide'].quantile(0.75)}")
print(f"Mean quality: {wine['quality'].mean():.4f}")
print(f"Best quality: {wine['quality'].max()}")

# 1.3 Quality vs total sulfur dioxide and pH, colored by alcohol, the feature most tied to quality
sns.scatterplot(data=wine, x="total sulfur dioxide", y="quality", hue="alcohol")
plt.show()
sns.scatterplot(data=wine, x="pH", y="quality", hue="alcohol")
plt.show()

# 1.4 Split first, then scale with training statistics only to avoid leakage
X = wine.drop(columns="quality")
y = wine["quality"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 1.5 Benchmark ElasticNet
# alpha is the overall penalty strength (lambda in class)
# l1_ratio is the L1 share of the penalty: 1 is pure Lasso, 0 is pure Ridge
print("\n========== 1.5 ==========")
enet = ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42)
enet.fit(X_train, y_train)
enet_mse = mean_squared_error(y_test, enet.predict(X_test))
print(f"MSE: {enet_mse:.4f}")
print(f"Coefficients: {enet.coef_}")

# 1.6 ElasticNetCV searches every alpha and l1_ratio pair with 5-fold CV
print("\n========== 1.6 ==========")
enet_cv = ElasticNetCV(alphas=[0.01, 0.1, 1.0, 10.0], l1_ratio=[0.1, 0.25, 0.5, 0.75, 0.9], random_state=42)
enet_cv.fit(X_train, y_train)
cv_mse = mean_squared_error(y_test, enet_cv.predict(X_test))
print(f"Best alpha: {enet_cv.alpha_}, best l1_ratio: {enet_cv.l1_ratio_}")
print(f"MSE: {cv_mse:.4f}")
print(f"Improvement: {(enet_mse - cv_mse) / enet_mse:.1%}")
print(pd.Series(enet_cv.coef_, index=X.columns).round(3))


# 2. Why minimizing the regularized training loss gives lambda* = 0
# The penalty lambda * ||w||^2 is never negative, so for any w the loss with lambda > 0 is at least
# the loss with lambda = 0. Training loss alone always prefers no penalty. Regularization only pays
# off on unseen data, so lambda has to be chosen by validation loss (cross-validation), not training loss.


# 3. Logistic regression: hearing test
data_dir = "logistic_regression_hearing_dataset_questions/logistic_regression_hearing_dataset_questions"
hearing = pd.read_csv(f"{data_dir}/hearing_test.csv")
print("\n========== 3.1 ==========")
print(hearing.head(6))

# 3.2 EDA
print("\n========== 3.2 ==========")
hearing.info()
print(hearing.describe())
q1, q3 = hearing["physical_score"].quantile([0.25, 0.75])
print(f"Mean age: {hearing['age'].mean():.3f}")
print(f"IQR of physical_score: {q3 - q1:.1f}")
print(f"Oldest participant: {hearing['age'].max()}")
print(hearing["test_result"].value_counts())

# 3.3 Plots
sns.scatterplot(data=hearing, x="age", y="physical_score", hue="test_result", alpha=0.5)
plt.show()
sns.pairplot(hearing, hue="test_result")
plt.show()

ax = plt.figure().add_subplot(projection="3d")
ax.scatter(hearing["age"], hearing["physical_score"], hearing["test_result"], c=hearing["test_result"])
ax.set_xlabel("Age")
ax.set_ylabel("Physical Score")
plt.show()

# 3.4 Split, then scale with training statistics
X = hearing.drop(columns="test_result")
y = hearing["test_result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 3.5 Train, read the coefficients, and score on the test set
print("\n========== 3.5 ==========")
log_model = LogisticRegression()
log_model.fit(X_train, y_train)
print(f"Coefficients (age, physical_score): {log_model.coef_}")
print(f"Intercept: {log_model.intercept_}")

y_pred = log_model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
