
import pandas as pd
import os

# Load campaign dataset
base_dir = os.path.dirname(os.path.dirname(__file__))

file_path = os.path.join(
    base_dir, "data", "synthetic_campaigns.csv"
)

df = pd.read_csv(file_path)

# Aggregate campaign performance
summary = df.groupby(
    ["campaign_id", "campaign_name", "platform"],
    as_index=False
).agg({
    "impressions": "sum",
    "clicks": "sum",
    "spend": "sum",
    "conversions": "sum",
    "revenue": "sum"
})

# Calculate overall campaign metrics
summary["CTR (%)"] = (
    summary["clicks"] / summary["impressions"]
) * 100

summary["CPC"] = (
    summary["spend"] / summary["clicks"].replace(0, 1)
)

summary["CPM"] = (
    summary["spend"] / summary["impressions"]
) * 1000

summary["CPA"] = (
    summary["spend"] /
    summary["conversions"].replace(0, float("nan"))
)

summary["ROAS"] = (
    summary["revenue"] /
    summary["spend"].replace(0, float("nan"))
)

# Performance segmentation
def classify_campaign(row):

    if row["ROAS"] >= 3:
        return "High Performing"

    elif row["ROAS"] >= 1.5:
        return "Average Performing"

    else:
        return "Underperforming"


summary["Performance"] = summary.apply(
    classify_campaign, axis=1
)

# Display results
print("\n===== CAMPAIGN PERFORMANCE ANALYSIS =====\n")

print(summary.round(2).to_string(index=False))

# Identify best and worst campaigns
best = summary.loc[summary["ROAS"].idxmax()]
worst = summary.loc[summary["ROAS"].idxmin()]

print("\n===== BEST CAMPAIGN =====")
print(best["campaign_name"], "- ROAS:", round(best["ROAS"], 2))

print("\n===== UNDERPERFORMING CAMPAIGN =====")
print(worst["campaign_name"], "- ROAS:", round(worst["ROAS"], 2))

# Save campaign report
output_file = os.path.join(
    base_dir, "reports", "campaign_analysis.csv"
)

summary.to_csv(output_file, index=False)

print("\nAnalytics report saved successfully!")
