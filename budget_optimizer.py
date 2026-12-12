import pandas as pd
import os

base_dir = os.path.dirname(os.path.dirname(__file__))
data_path = os.path.join(base_dir, "data", "synthetic_campaigns.csv")

df = pd.read_csv(data_path)

# Calculate campaign performance
summary = df.groupby(
    ["campaign_id", "campaign_name"]
).agg({
    "daily_budget": "mean",
    "spend": "sum",
    "revenue": "sum",
    "conversions": "sum"
}).reset_index()

summary["ROAS"] = summary["revenue"] / summary["spend"]

# Total daily budget
total_budget = summary["daily_budget"].sum()

# Assign budget based on ROAS
summary["budget_weight"] = summary["ROAS"] / summary["ROAS"].sum()

summary["recommended_budget"] = (
    summary["budget_weight"] * total_budget
).round(2)

summary["budget_change"] = (
    summary["recommended_budget"] - summary["daily_budget"]
).round(2)

print("\n===== AI BUDGET OPTIMIZATION =====")
print("Total Daily Budget: ₹", round(total_budget, 2))

print(summary[[
    "campaign_id",
    "campaign_name",
    "daily_budget",
    "ROAS",
    "recommended_budget",
    "budget_change"
]].to_string(index=False))

# Save recommendations
output_path = os.path.join(
    base_dir, "reports", "budget_recommendations.csv"
)

summary.to_csv(output_path, index=False)

print("\nBudget recommendations saved successfully!")
print("File:", output_path)