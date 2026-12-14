# %% [markdown]
# # Project 4: First Machine Learning Classifier (Decision Tree on Titanic)
# Goal: predict whether a passenger survived.

# %%
import joblib
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)

df = sns.load_dataset("titanic")
features_num = ["age", "sibsp", "parch", "fare"]
features_cat = ["pclass", "sex", "embarked"]
X = df[features_num + features_cat].copy()
X["pclass"] = X["pclass"].astype(str)
y = df["survived"]

# %% [markdown]
# ## 1. Train / test split (stratified so both sets keep the same survival ratio)

# %%
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print(X_train.shape, X_test.shape)

# %% [markdown]
# ## 2. Pipeline: preprocessing + model
# Putting preprocessing inside the pipeline prevents data leakage and lets the web app take raw inputs.

# %%
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), features_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), features_cat),
])
pipe = Pipeline([("pre", pre), ("model", DecisionTreeClassifier(random_state=42))])

# %% [markdown]
# ## 3. Baseline and hyperparameter tuning

# %%
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline accuracy (always predict majority):", round(baseline.score(X_test, y_test), 3))

grid = GridSearchCV(pipe, {"model__max_depth": [2, 3, 4, 5, 6, 8, None],
                           "model__min_samples_leaf": [1, 5, 10, 20]},
                    cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)
print("Best params:", grid.best_params_, "| CV accuracy:", round(grid.best_score_, 3))
best = grid.best_estimator_

# %% [markdown]
# ## 4. Evaluation

# %%
pred = best.predict(X_test)
metrics = {"Accuracy": accuracy_score(y_test, pred), "Precision": precision_score(y_test, pred),
           "Recall": recall_score(y_test, pred), "F1": f1_score(y_test, pred)}
for k, v in metrics.items():
    print(f"{k:10s}{v:.3f}")
print(classification_report(y_test, pred, target_names=["Died", "Survived"]))

# %%
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Died", "Survived"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Confusion Matrix (test set)")
fig.tight_layout(); fig.savefig("confusion_matrix.png", dpi=150); plt.show()

# %% [markdown]
# **Reading the matrix:** precision = of those predicted "Survived", how many really survived.
# Recall = of those who really survived, how many we found.

# %% [markdown]
# ## 5. Feature importance and tree

# %%
names = best.named_steps["pre"].get_feature_names_out()
imp = pd.Series(best.named_steps["model"].feature_importances_, index=names).sort_values()
fig, ax = plt.subplots(figsize=(6, 4))
imp.tail(8).plot.barh(ax=ax, color="#1f4e79"); ax.set_title("Top Feature Importances")
fig.tight_layout(); fig.savefig("feature_importance.png", dpi=150); plt.show()

fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(best.named_steps["model"], feature_names=names, class_names=["Died", "Survived"],
          filled=True, rounded=True, max_depth=3, fontsize=8, ax=ax)
fig.savefig("decision_tree.png", dpi=130); plt.show()

# %% [markdown]
# ## 6. Cross-validation sanity check and save

# %%
cv = cross_val_score(best, X, y, cv=5)
print("5-fold CV accuracy: %.3f +/- %.3f" % (cv.mean(), cv.std()))
joblib.dump(best, "titanic_model.joblib")
print("Saved titanic_model.joblib")

# %% [markdown]
# ## 7. Conclusions
# - The tree beats the majority-class baseline (~62%) by a clear margin.
# - `sex` and `pclass`/`fare` dominate importance, matching the EDA in Project 1.
# - Limitations: small dataset, no tuning of the decision threshold, a single train/test split.
# - Next steps: try Random Forest / Logistic Regression and compare with cross-validation.
