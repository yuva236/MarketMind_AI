
import pandas as pd
import os

base_dir = os.path.dirname(os.path.dirname(__file__))

data_path = os.path.join(
    base_dir, "data", "synthetic_campaigns.csv"
)

budget_path = os.path.join(
    base_dir, "reports", "budget_recommendations.csv"
)

anomaly_path = os.path.join(
    base_dir, "reports", "anomaly_report.csv"
)

# Load datasets
df = pd.read_csv(data_path)
budget_df = pd.read_csv(budget_path)

# Campaign-level analysis
summary = df.groupby(
    ["campaign_id", "campaign_name", "platform"]
).agg({
    "impressions": "sum",
    "clicks": "sum",
    "spend": "sum",
    "conversions": "sum",
    "revenue": "sum"
}).reset_index()

summary["CTR"] = (
    summary["clicks"] / summary["impressions"]
) * 100

summary["ROAS"] = (
    summary["revenue"] / summary["spend"]
)

summary["CPA"] = (
    summary["spend"] /
    summary["conversions"].replace(0, pd.NA)
)

# Generate recommendations
recommendations = []

for _, row in summary.iterrows():

    campaign_id = row["campaign_id"]
    campaign_name = row["campaign_name"]

    print("\n" + "=" * 55)
    print("CAMPAIGN:", campaign_name)
    print("=" * 55)

    suggestions = []

    if row["ROAS"] >= 5:
        suggestions.append(
            "Strong ROAS. Consider gradually increasing budget."
        )
    elif row["ROAS"] >= 2:
        suggestions.append(
            "Moderate ROAS. Test new creatives and audience segments."
        )
    else:
        suggestions.append(
            "Low ROAS. Review targeting, landing page and campaign costs."
        )

    if row["CTR"] < 2:
        suggestions.append(
            "Low CTR. Improve ad headlines, visuals and call-to-action."
        )

    if row["CPA"] > 200:
        suggestions.append(
            "High CPA. Optimize conversion funnel and audience targeting."
        )

    budget_row = budget_df[
        budget_df["campaign_id"] == campaign_id
    ]

    if not budget_row.empty:
        recommended_budget = budget_row.iloc[0][
            "recommended_budget"
        ]

        suggestions.append(
            f"Suggested daily budget: Rs. {recommended_budget:.2f}"
        )

    for suggestion in suggestions:
        print("-", suggestion)

    recommendations.append({
        "campaign_id": campaign_id,
        "campaign_name": campaign_name,
        "CTR": round(row["CTR"], 2),
        "ROAS": round(row["ROAS"], 2),
        "CPA": round(row["CPA"], 2)
            if pd.notna(row["CPA"]) else None,
        "recommendations": " | ".join(suggestions)
    })

# Save recommendations
output = pd.DataFrame(recommendations)

output_path = os.path.join(
    base_dir, "reports", "ai_recommendations.csv"
)

output.to_csv(output_path, index=False)

print("\n" + "=" * 55)
print("AI RECOMMENDATION REPORT GENERATED!")
print("Saved at:", output_path)
print("=" * 55)
