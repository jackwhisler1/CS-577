# CS 577 Data Science with Python
# HW6
# Jon Whisler

from io import BytesIO

import graphviz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_graphviz, plot_tree


# Renders an export_graphviz tree in a matplotlib window (needs Graphviz installed)
def show_graphviz(tree, feature_names):
    dot = export_graphviz(tree, feature_names=feature_names, filled=True, rounded=True)
    png = graphviz.Source(dot).pipe(format="png")
    plt.figure(figsize=(14, 10))
    plt.imshow(plt.imread(BytesIO(png)))
    plt.axis("off")
    plt.show()


pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)


# 1. Classification trees: Palmer penguins

# Imports and DataFrame
df = pd.read_csv("DATA/DATA/penguins_size.csv")

print("========== 1.1 Data ==========")
features = df.columns.drop("species")
print(f"Features ({len(features)}): {list(features)}")
print(f"Data points: {len(df)}")
print(df.tail(6))

print("\n========== 1.2 Missing data ==========")
missing = df.isna().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print(f"Features missing data: {len(missing)}")
print(missing)
print(f"{missing.index[0]} is missing {missing.iloc[0] / len(df):.2%} of rows")
# Under 10%, so drop the incomplete rows
df = df.dropna()
print(f"Rows left: {len(df)}")

print("\n========== 1.3 Feature values ==========")
print(f"island: {df['island'].unique().tolist()}")
print(f"sex: {df['sex'].unique().tolist()}")
# "." means the sex wasn't recorded
df = df[df["sex"] != "."]
print(f"Rows left after removing sex '.': {len(df)}")
print(f"species: {df['species'].unique().tolist()}")

# 1.4 Data visualization
# Adelie stands apart on culmen length. Chinstrap and Gentoo overlap on length but split on depth.
sns.scatterplot(data=df, x="culmen_length_mm", y="culmen_depth_mm", hue="species", palette="Dark2")
plt.show()
sns.pairplot(df, hue="species", palette="Dark2")
plt.show()
# Adelie is well separated for both sexes. Chinstrap and Gentoo overlap more for females, so males separate a bit better.
sns.catplot(data=df, x="species", y="culmen_length_mm", hue="species", col="sex", kind="box", palette="Dark2")
plt.show()

print("\n========== 1.5 One-hot encoding ==========")
print(pd.get_dummies(df, dtype=int))
# With L values, the last column is implied when the other L-1 are all 0, so it adds no information
X = pd.get_dummies(df.drop(columns="species"), drop_first=True, dtype=int)
y = df["species"]
print(X)

print("\n========== 1.6 Train | test split ==========")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=101)
# Default parameters. random_state fixes how ties between equally good splits are broken.
tree = DecisionTreeClassifier(random_state=42)
tree.fit(X_train, y_train)
print(confusion_matrix(y_test, tree.predict(X_test)))
ConfusionMatrixDisplay.from_estimator(tree, X_test, y_test)
plt.show()
plt.figure(figsize=(18, 12))
plot_tree(tree, filled=True, feature_names=X.columns)
plt.show()


# 1.7 Hyperparameters
def fit_and_draw(name, **params):
    model = DecisionTreeClassifier(random_state=42, **params)
    model.fit(X_train, y_train)
    print(f"\n{name}")
    print(confusion_matrix(y_test, model.predict(X_test)))
    plt.figure(figsize=(14, 8))
    plot_tree(model, filled=True, feature_names=X.columns, fontsize=10)
    plt.title(name)
    plt.show()


print("\n========== 1.7 Hyperparameters ==========")
fit_and_draw("max_depth=2", max_depth=2)
fit_and_draw("max_leaf_nodes=3", max_leaf_nodes=3)
fit_and_draw("criterion='entropy'", criterion="entropy")


# 2. Regression trees: Hitters
plt.style.use("seaborn-v0_8-bright")

# The first column holds player names, so use it as the index
hitters = pd.read_csv("DATA/DATA/Hitters.csv", index_col=0)

print("\n========== 2.1 Data ==========")
print(f"Features (excluding Salary): {hitters.shape[1] - 1}")
print(f"Data points: {len(hitters)}")
# isna().sum() counts missing entries per column. Only Salary has any, so no features are missing data.
print(hitters.isna().sum()[hitters.isna().sum() > 0])
hitters = hitters.dropna()
print(f"Rows with a salary: {len(hitters)}")

# 2.2 Features and log salary label
X = hitters[["Years", "Hits"]]
y = np.log(hitters["Salary"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
hitters["Salary"].hist(ax=axes[0])
axes[0].set(title="Right-skewed Distribution", xlabel="Salary")
y.hist(ax=axes[1])
axes[1].set(title="More Gaussian", xlabel="Log(Salary)")
plt.show()

# 2.3 Tree on all the data with at most 5 leaves
reg = DecisionTreeRegressor(max_leaf_nodes=5, random_state=42)
reg.fit(X, y)
show_graphviz(reg, X.columns)

# 2.4 Decision regions, using the thresholds from the tree above
plt.figure(figsize=(7, 6))
plt.scatter(X["Years"], X["Hits"], color="red", s=20)
plt.vlines(4.5, X["Hits"].min() - 5, X["Hits"].max() + 5)
plt.vlines(3.5, 15.5, X["Hits"].max() + 5)
plt.hlines(15.5, X["Years"].min() - 0.5, 4.5)
plt.hlines(117.5, 4.5, X["Years"].max() + 0.5)
for label, x_pos, y_pos in [("1", 2, 5), ("2", 1.5, 110), ("3", 3.6, 125), ("4", 12, 60), ("5", 12, 175)]:
    plt.text(x_pos, y_pos, f"$R_{label}$", fontsize=16)
plt.xticks([1, 3.5, 4.5, 24])
plt.yticks([1, 15.5, 117.5, 238])
plt.xlabel("Years")
plt.ylabel("Hits")
plt.show()

print("\n========== 2.4 Points per region ==========")
regions = pd.Series(np.select(
    [(X["Years"] <= 4.5) & (X["Hits"] <= 15.5), X["Years"] <= 3.5, X["Years"] <= 4.5, X["Hits"] <= 117.5],
    ["R1", "R2", "R3", "R4"], "R5"))
print(regions.value_counts().sort_index())
# Each region count matches the samples in its leaf
print(f"Leaf samples: {sorted(pd.Series(reg.apply(X)).value_counts().tolist())}")

# 2.5 Same tree with plot_tree
plt.figure(figsize=(10, 6))
plot_tree(reg)
plt.show()

print("\n========== 2.6 Train | test split ==========")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
# Full-size tree on the training set, so the test set can be used to judge it
full_tree = DecisionTreeRegressor(random_state=42)
full_tree.fit(X_train, y_train)
show_graphviz(full_tree, X.columns)
# Yes, it overfits: many leaves hold only 1 or 2 players and training error is near 0
print(f"Leaves: {full_tree.get_n_leaves()}, depth: {full_tree.get_depth()}")
print(f"Train R^2: {full_tree.score(X_train, y_train):.4f}, test R^2: {full_tree.score(X_test, y_test):.4f}")

print("\n========== 2.7 Regularized loss ==========")
# Returns the alphas where the pruned tree changes, and the total leaf impurity of each pruned tree
path = full_tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = list(path.ccp_alphas)
print(f"Number of alphas: {len(ccp_alphas)}")
# Impurity rises with alpha: a bigger penalty prunes more leaves, so the tree fits the training data worse
plt.plot(ccp_alphas, path.impurities, marker="s")
plt.xlabel(r"$\alpha$")
plt.ylabel("Total Leaf Impurity")
plt.grid()
plt.show()

print("\n========== 2.8 Tree for each alpha ==========")
trees = [DecisionTreeRegressor(random_state=42, ccp_alpha=a).fit(X_train, y_train) for a in ccp_alphas]
print(f"Last tree: {trees[-1].tree_.node_count} node, alpha = {ccp_alphas[-1]:.4f}")

print("\n========== 2.9 Train and test R^2 vs alpha ==========")
# score() for a regressor is R^2
train_scores = [t.score(X_train, y_train) for t in trees]
test_scores = [t.score(X_test, y_test) for t in trees]
plt.plot(ccp_alphas, train_scores, marker="*", color="orange", label="train")
plt.plot(ccp_alphas, test_scores, marker="*", color="blue", label="test")
plt.title("Accuracy vs alpha for training and testing sets")
plt.xlabel("alpha")
plt.ylabel("accuracy")
plt.legend()
plt.grid()
plt.show()
# Choose the alpha with the best test score
best = int(np.argmax(test_scores))
alpha_star = ccp_alphas[best]
print(f"alpha* = {alpha_star:.4f}, train R^2 = {train_scores[best]:.4f}, test R^2 = {test_scores[best]:.4f}")

print("\n========== 2.10 Optimal tree ==========")
best_tree = trees[best]
show_graphviz(best_tree, X.columns)
print(f"Leaves in T_alpha*: {best_tree.get_n_leaves()}")
print(f"Leaves in full tree: {full_tree.get_n_leaves()}")
print(f"Reduction: {full_tree.get_n_leaves() - best_tree.get_n_leaves()} leaves")
