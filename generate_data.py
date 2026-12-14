"""Creates a realistic made-up e-commerce order table (orders.csv). Seeded so it is reproducible."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
n_customers, n_orders = 1200, 9000
categories = {"Electronics": (80, 400), "Clothing": (20, 120), "Home & Kitchen": (15, 200),
              "Beauty": (10, 80), "Books": (8, 40), "Sports": (20, 250)}
regions = ["North", "South", "East", "West"]
channels = ["Organic", "Paid Ads", "Email", "Referral"]

cust = pd.DataFrame({"customer_id": [f"C{i:04d}" for i in range(n_customers)],
                     "region": rng.choice(regions, n_customers, p=[.3, .25, .2, .25]),
                     "channel": rng.choice(channels, n_customers, p=[.4, .3, .2, .1])})
# Heavy-tailed customer activity: a few loyal customers order a lot
weights = rng.pareto(1.5, n_customers) + 1
weights /= weights.sum()
cid = rng.choice(cust.customer_id, n_orders, p=weights)

dates = pd.date_range("2024-01-01", "2025-12-31")
season = np.array([1 + 0.5 * (d.month in (11, 12)) + 0.003 * (d - dates[0]).days for d in dates])
order_date = rng.choice(dates, n_orders, p=season / season.sum())

cat = rng.choice(list(categories), n_orders, p=[.18, .25, .2, .12, .1, .15])
price = np.array([rng.uniform(*categories[c]) for c in cat]).round(2)
qty = rng.choice([1, 2, 3, 4], n_orders, p=[.65, .2, .1, .05])
orders = pd.DataFrame({"order_id": [f"O{i:05d}" for i in range(n_orders)], "customer_id": cid,
                       "order_date": order_date, "category": cat, "unit_price": price, "quantity": qty})
orders["revenue"] = (orders.unit_price * orders.quantity).round(2)
orders = orders.merge(cust, on="customer_id").sort_values("order_date")
orders.to_csv("orders.csv", index=False)
print("Saved orders.csv", orders.shape)
