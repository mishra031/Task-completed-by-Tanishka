# %% [markdown]
# # Project 3: Customer Segments, Churn and Revenue Trend Analysis
# Dataset: synthetic e-commerce orders (run `generate_data.py` first), 2024-2025.

# %%
import os
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns

sns.set_theme(style="whitegrid")
os.makedirs("figures", exist_ok=True)
if not os.path.exists("orders.csv"):
    exec(open("generate_data.py").read())
df = pd.read_csv("orders.csv", parse_dates=["order_date"])
df.head()

# %% [markdown]
# ## 1. Data quality

# %%
print(df.shape, "| missing:", df.isna().sum().sum(), "| duplicate orders:", df.order_id.duplicated().sum())
print("Date range:", df.order_date.min().date(), "to", df.order_date.max().date())
print("Total revenue: ${:,.0f} | Orders: {:,} | Customers: {:,} | AOV: ${:.2f}".format(
    df.revenue.sum(), len(df), df.customer_id.nunique(), df.revenue.mean()))

# %% [markdown]
# ## 2. Revenue trend

# %%
df["month"] = df.order_date.dt.to_period("M")
monthly = df.groupby("month").agg(revenue=("revenue", "sum"), orders=("order_id", "count")).reset_index()
monthly["mom_growth_%"] = monthly.revenue.pct_change().mul(100).round(1)
monthly["rolling_3m"] = monthly.revenue.rolling(3).mean()

fig, ax = plt.subplots(figsize=(10, 4.5))
x = monthly.month.dt.to_timestamp()
ax.plot(x, monthly.revenue, marker="o", label="Monthly revenue")
ax.plot(x, monthly.rolling_3m, ls="--", color="crimson", label="3-month average")
ax.set(title="Monthly Revenue Trend", ylabel="Revenue ($)"); ax.legend()
fig.tight_layout(); fig.savefig("figures/01_revenue_trend.png", dpi=150); plt.show()
monthly.tail()

# %%
yearly = df.groupby(df.order_date.dt.year).revenue.sum()
print("Year-over-year growth: {:.1%}".format(yearly[2025] / yearly[2024] - 1))
best = monthly.loc[monthly.revenue.idxmax()]
print("Peak month:", best.month, "${:,.0f}".format(best.revenue))

# %% [markdown]
# ## 3. Category, region and channel performance

# %%
cat = df.groupby("category").agg(revenue=("revenue", "sum"), orders=("order_id", "count"),
                                 aov=("revenue", "mean")).sort_values("revenue", ascending=False).round(0)
cat["share_%"] = (cat.revenue / cat.revenue.sum() * 100).round(1)
print(cat)

pivot = df.pivot_table(index="category", columns="region", values="revenue", aggfunc="sum").round(0)
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
cat.revenue.plot.barh(ax=axes[0], color="#1f4e79"); axes[0].invert_yaxis(); axes[0].set_title("Revenue by Category")
sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[1]); axes[1].set_title("Revenue: Category x Region")
fig.tight_layout(); fig.savefig("figures/02_category_region.png", dpi=150); plt.show()

# %%
print(df.groupby("channel").agg(customers=("customer_id", "nunique"), revenue=("revenue", "sum"),
                                aov=("revenue", "mean")).round(1))

# %% [markdown]
# ## 4. Customer segmentation (RFM)
# Recency (days since last order), Frequency (orders), Monetary (total spend).

# %%
snapshot = df.order_date.max() + pd.Timedelta(days=1)
rfm = df.groupby("customer_id").agg(recency=("order_date", lambda s: (snapshot - s.max()).days),
                                    frequency=("order_id", "count"), monetary=("revenue", "sum"))
rfm["R"] = pd.qcut(rfm.recency, 4, labels=[4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm.frequency.rank(method="first"), 4, labels=[1, 2, 3, 4]).astype(int)
rfm["M"] = pd.qcut(rfm.monetary, 4, labels=[1, 2, 3, 4]).astype(int)
rfm["score"] = rfm[["R", "F", "M"]].sum(axis=1)

def segment(r):
    if r.score >= 10: return "Champions"
    if r.score >= 8: return "Loyal"
    if r.R <= 2 and r.score >= 6: return "At Risk"
    if r.score >= 6: return "Potential"
    return "Lost / Low value"
rfm["segment"] = rfm.apply(segment, axis=1)

seg = rfm.groupby("segment").agg(customers=("monetary", "size"), revenue=("monetary", "sum"),
                                 avg_orders=("frequency", "mean"), avg_recency=("recency", "mean")).round(1)
seg["revenue_share_%"] = (seg.revenue / seg.revenue.sum() * 100).round(1)
seg.sort_values("revenue", ascending=False)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
seg.sort_values("revenue").revenue.plot.barh(ax=ax, color="#2e86ab")
ax.set(title="Revenue by Customer Segment", xlabel="Revenue ($)")
fig.tight_layout(); fig.savefig("figures/03_segments.png", dpi=150); plt.show()

top10 = rfm.monetary.nlargest(int(len(rfm) * .1)).sum() / rfm.monetary.sum()
print(f"Top 10% of customers generate {top10:.1%} of revenue")

# %% [markdown]
# ## 5. Churn
# A customer is "churned" if they have not ordered in the last 180 days.

# %%
rfm["churned"] = rfm.recency > 180
print(f"Churn rate: {rfm.churned.mean():.1%}")
churn = rfm.join(df.drop_duplicates("customer_id").set_index("customer_id")[["region", "channel"]])
print(churn.groupby("channel").churned.mean().mul(100).round(1))
print(churn.groupby("region").churned.mean().mul(100).round(1))
print(churn.groupby(pd.cut(churn.frequency, [0, 1, 3, 7, 1000])).churned.mean().mul(100).round(1))

# %%
rfm.to_csv("customer_segments.csv")
seg.to_csv("segment_summary.csv")

# %% [markdown]
# ## 6. One-page business brief  (see `business_brief.md`)
