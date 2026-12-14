# %% [markdown]
# # Project 2: Data Visualization with Matplotlib & Seaborn

# %%
import os
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
os.makedirs("figures", exist_ok=True)
tips = sns.load_dataset("tips")
titanic = sns.load_dataset("titanic")

# %% [markdown]
# ## 1. Histogram: how big are the bills?

# %%
fig, ax = plt.subplots(figsize=(7, 4))
sns.histplot(tips.total_bill, bins=20, kde=True, color="#1f4e79", ax=ax)
ax.axvline(tips.total_bill.mean(), color="crimson", ls="--", label=f"Mean ${tips.total_bill.mean():.2f}")
ax.set(title="Distribution of Total Bill", xlabel="Total bill ($)", ylabel="Number of parties")
ax.legend()
fig.tight_layout(); fig.savefig("figures/01_histogram_total_bill.png", dpi=150); plt.show()

# %% [markdown]
# ## 2. Box plot: tips by day, split by time

# %%
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=tips, x="day", y="tip", hue="time", palette="Set2", ax=ax)
ax.set(title="Tip Amount by Day and Meal Time", xlabel="Day", ylabel="Tip ($)")
fig.tight_layout(); fig.savefig("figures/02_boxplot_tip_by_day.png", dpi=150); plt.show()

# %% [markdown]
# ## 3. Scatter plot: bill vs tip

# %%
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.scatterplot(data=tips, x="total_bill", y="tip", hue="smoker", size="size", alpha=.8, ax=ax)
sns.regplot(data=tips, x="total_bill", y="tip", scatter=False, color="gray", ax=ax)
ax.set(title="Tip vs Total Bill", xlabel="Total bill ($)", ylabel="Tip ($)")
fig.tight_layout(); fig.savefig("figures/03_scatter_bill_tip.png", dpi=150); plt.show()

# %% [markdown]
# ## 4. Correlation heatmap

# %%
corr = tips[["total_bill", "tip", "size"]].corr()
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Correlation Matrix (Tips)")
fig.tight_layout(); fig.savefig("figures/04_heatmap_correlation.png", dpi=150); plt.show()

# %% [markdown]
# ## 5. Bar chart: average tip percentage by day

# %%
tips["tip_pct"] = tips.tip / tips.total_bill * 100
fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(data=tips, x="day", y="tip_pct", errorbar="sd", color="#2e86ab", ax=ax)
ax.set(title="Average Tip % by Day (error bars = SD)", xlabel="Day", ylabel="Tip %")
fig.tight_layout(); fig.savefig("figures/05_bar_tip_pct.png", dpi=150); plt.show()

# %% [markdown]
# ## 6. Titanic: survival by class and sex

# %%
fig, ax = plt.subplots(figsize=(7, 4))
sns.barplot(data=titanic, x="class", y="survived", hue="sex", palette="viridis", errorbar=None, ax=ax)
ax.set(title="Survival Rate by Class and Sex", xlabel="Class", ylabel="Survival rate")
fig.tight_layout(); fig.savefig("figures/06_titanic_survival.png", dpi=150); plt.show()

# %% [markdown]
# ## 7. Age distribution by survival (violin)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
sns.violinplot(data=titanic, x="survived", y="age", hue="sex", split=True, inner="quart", ax=ax)
ax.set(title="Age Distribution by Survival", xlabel="Survived (0 = No, 1 = Yes)", ylabel="Age")
fig.tight_layout(); fig.savefig("figures/07_violin_age.png", dpi=150); plt.show()

# %% [markdown]
# ## 8. Pair plot

# %%
g = sns.pairplot(tips, vars=["total_bill", "tip", "size"], hue="time", corner=True)
g.figure.suptitle("Pair Plot of Tips Data", y=1.02)
g.savefig("figures/08_pairplot.png", dpi=120); plt.show()

# %% [markdown]
# ## 9. Subplot dashboard

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=tips, x="day", hue="time", ax=axes[0]); axes[0].set_title("Visits by Day")
sns.histplot(tips.tip, bins=15, ax=axes[1], color="teal"); axes[1].set_title("Tip Distribution")
sns.boxplot(data=tips, x="size", y="total_bill", ax=axes[2]); axes[2].set_title("Bill by Party Size")
fig.tight_layout(); fig.savefig("figures/09_dashboard.png", dpi=150); plt.show()

# %% [markdown]
# ## Takeaways
# - Bills are right-skewed; most parties spend $10-$25.
# - Tip is positively correlated with bill (~0.68), party size less so.
# - Tip percentage is fairly stable across days (about 15-17%).
# - Chart choice: histogram for distribution, box plot for group comparison, heatmap for correlation.
