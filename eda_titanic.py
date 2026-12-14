# %% [markdown]
# # Project 1: Exploratory Data Analysis on Titanic
# **Questions I want to answer**
# 1. Did women survive more than men?
# 2. Did ticket class matter?
# 3. Was age related to survival?

# %%
import pandas as pd
import numpy as np
import seaborn as sns

df = sns.load_dataset("titanic")
df.head()

# %% [markdown]
# ## 1. Structure and data quality

# %%
print("Shape:", df.shape)
df.info()

# %%
missing = df.isna().sum().sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(1)
pd.DataFrame({"missing": missing, "percent": missing_pct}).query("missing > 0")

# %%
print("Duplicate rows:", df.duplicated().sum())
df.describe().T

# %% [markdown]
# ## 2. Cleaning
# `deck` is ~77% missing, so I drop it. `age` is imputed with the median of each class/sex group,
# `embarked` with the mode.

# %%
clean = df.drop(columns=["deck", "alive", "embark_town", "who", "adult_male", "alone"])
clean["age"] = clean.groupby(["pclass", "sex"])["age"].transform(lambda s: s.fillna(s.median()))
clean["embarked"] = clean["embarked"].fillna(clean["embarked"].mode()[0])
print(clean.isna().sum().sum(), "missing values left")

# %% [markdown]
# ## 3. Question 1: Sex and survival

# %%
print(f"Overall survival rate: {clean.survived.mean():.1%}")
sex_rate = clean.groupby("sex")["survived"].agg(["mean", "sum", "count"])
sex_rate["mean"] = (sex_rate["mean"] * 100).round(1)
sex_rate

# %% [markdown]
# ## 4. Question 2: Ticket class

# %%
class_rate = clean.groupby("pclass")["survived"].mean().mul(100).round(1)
print(class_rate)
pd.crosstab([clean.pclass], clean.sex, values=clean.survived, aggfunc="mean").round(2)

# %% [markdown]
# ## 5. Question 3: Age

# %%
clean["age_group"] = pd.cut(clean.age, [0, 12, 18, 35, 60, 100],
                            labels=["Child", "Teen", "Young adult", "Adult", "Senior"])
print(clean.groupby("age_group", observed=True)["survived"].agg(["mean", "count"]).round(2))
print("Correlation age vs survived:", round(clean.age.corr(clean.survived), 3))

# %% [markdown]
# ## 6. Other statistics

# %%
print(clean.groupby("pclass")["fare"].agg(["mean", "median", "max"]).round(2))
print("Fare skewness:", round(clean.fare.skew(), 2))
clean.groupby("embarked")["survived"].mean().round(2)

# %% [markdown]
# ## 7. Key insights
# - Roughly 38% of passengers survived overall.
# - Women survived at about 74% versus about 19% for men.
# - Survival fell with class: ~63% (1st), ~47% (2nd), ~24% (3rd).
# - Children had the highest survival rate; age has only a weak linear correlation with survival.
# - Fare is strongly right-skewed, so median is a better summary than mean.
# - Sex and class interact: 1st/2nd class women survived at over 90%.
