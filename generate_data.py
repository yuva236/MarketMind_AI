
import pandas as pd
import numpy as np
import os

# Reproducible synthetic data
np.random.seed(42)

# Create 90 days of campaign data
dates = pd.date_range(
    start="2026-09-01",
    periods=90,
    freq="D"
)

campaigns = [
    {
        "campaign_id": "CAMP_A",
        "campaign_name": "Brand Awareness",
        "platform": "Google Ads",
        "daily_budget": 2000,
        "audience": "Age 18-25",
        "base_ctr": 0.055,
        "base_conversion": 0.08
    },
    {
        "campaign_id": "CAMP_B",
        "campaign_name": "Product Promotion",
        "platform": "Meta Ads",
        "daily_budget": 3000,
        "audience": "Age 26-40",
        "base_ctr": 0.035,
        "base_conversion": 0.05
    },
    {
        "campaign_id": "CAMP_C",
        "campaign_name": "Retargeting Campaign",
        "platform": "Google Ads",
        "daily_budget": 1500,
        "audience": "Age 41-55",
        "base_ctr": 0.018,
        "base_conversion": 0.025
    }
]

records = []

for campaign in campaigns:

    for date in dates:

        impressions = np.random.randint(5000, 15000)

        # Campaign performance decline for Campaign C
        decline = 0.65 if (
            campaign["campaign_id"] == "CAMP_C"
            and date >= pd.Timestamp("2026-10-30")
        ) else 1.0

        ctr = campaign["base_ctr"] * decline
        clicks = int(impressions * np.random.uniform(
            ctr * 0.85, ctr * 1.15
        ))

        spend = round(
            np.random.uniform(0.7, 1.0)
            * campaign["daily_budget"], 2
        )

        cpc = spend / max(clicks, 1)

        conversion_rate = campaign["base_conversion"] * decline

        conversions = np.random.binomial(
            clicks,
            min(conversion_rate, 0.95)
        )

        revenue = round(
            conversions * np.random.uniform(300, 700), 2
        )

        records.append({
            "date": date,
            "campaign_id": campaign["campaign_id"],
            "campaign_name": campaign["campaign_name"],
            "platform": campaign["platform"],
            "daily_budget": campaign["daily_budget"],
            "audience": campaign["audience"],
            "impressions": impressions,
            "clicks": clicks,
            "spend": spend,
            "cpc": round(cpc, 2),
            "conversions": conversions,
            "revenue": revenue,
            "creative_type": np.random.choice(
                ["Image", "Video", "Carousel"]
            )
        })

# Create DataFrame
df = pd.DataFrame(records)

# Calculate marketing metrics
df["ctr"] = (
    df["clicks"] / df["impressions"]
) * 100

df["cpm"] = (
    df["spend"] / df["impressions"]
) * 1000

df["cpa"] = (
    df["spend"] / df["conversions"].replace(0, np.nan)
)

df["roas"] = (
    df["revenue"] / df["spend"]
)

# Save CSV file
output_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data",
    "synthetic_campaigns.csv"
)

df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print("Total records:", len(df))
print("Campaigns:", df["campaign_id"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Saved at:", output_path)
