# Business Brief: E-commerce Sales and Customer Analysis

## Context
Analysis of 9,000 orders from 1,200 customers (Jan 2024 – Dec 2025) to understand revenue trends, which customers matter most, and where we lose customers. (Data is synthetic and seeded; figures below come from `sales_analysis.py`.)

## Key findings
1. **Revenue is growing with a strong Nov–Dec seasonal peak.** Total revenue is about $1.51M; 2025 revenue grew roughly 69% over 2024, and the peak month was Dec 2025 (~$112K).
2. **Revenue is concentrated.** The top 10% of customers generate about 44% of revenue.
3. **Electronics leads revenue (38.5% share)** despite fewer orders than Clothing, because its average order value (~$366) is far higher.
4. **Overall churn (no order in 180 days) is 18.1%.** One-time buyers churn at about 59% versus about 10% for customers with 4–7 orders; Referral has the lowest churn (13.6%) and Organic the highest (19.8%).

## Recommendations
- Protect Champions with early access and loyalty rewards.
- Run win-back email campaigns for the "At Risk" segment before they pass the 180-day churn line.
- Push a second-purchase incentive within 30 days of the first order.
- Increase inventory and ad spend ahead of Nov–Dec.
- Shift budget toward the acquisition channel with the lowest churn and highest AOV.

## Next steps
- Validate findings on real customer data.
- Add margin data so we can rank segments by profit, not revenue.
- Build a predictive churn model (see Project 4 approach).
- A/B test the win-back campaign.
