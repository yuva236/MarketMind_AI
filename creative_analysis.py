
import pandas as pd
import os

base_dir = os.path.dirname(os.path.dirname(__file__))

data_path = os.path.join(
    base_dir, "data", "synthetic_campaigns.csv"
)

df = pd.read_csv(data_path)

# Analyze creative performance
creative_summary = df.groupby("creative_type").agg({
    "impressions": "sum",
    "clicks": "sum",
    "spend": "sum",
    "conversions": "sum",
    "revenue": "sum"
}).reset_index()

creative_summary["CTR"] = (
    creative_summary["clicks"] /
    creative_summary["impressions"]
) * 100

creative_summary["CPC"] = (
    creative_summary["spend"] /
    creative_summary["clicks"]
)

creative_summary["CPA"] = (
    creative_summary["spend"] /
    creative_summary["conversions"].replace(0, pd.NA)
)

creative_summary["ROAS"] = (
    creative_summary["revenue"] /
    creative_summary["spend"]
)

print("\n===== CREATIVE PERFORMANCE ANALYSIS =====")

print(
    creative_summary.round(2).to_string(index=False)
)

# Identify best creative
best_creative = creative_summary.loc[
    creative_summary["ROAS"].idxmax()
]

print("\n===== BEST PERFORMING CREATIVE =====")
print("Creative Type:", best_creative["creative_type"])
print("CTR:", round(best_creative["CTR"], 2), "%")
print("ROAS:", round(best_creative["ROAS"], 2))

# Save report
output_path = os.path.join(
    base_dir, "reports", "creative_performance.csv"
)

creative_summary.to_csv(output_path, index=False)

print("\nCreative analysis report generated successfully!")
print("Saved at:", output_path)
