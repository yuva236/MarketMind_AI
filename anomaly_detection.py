
import pandas as pd
import os

# Project folder path
base_dir = os.path.dirname(os.path.dirname(__file__))

# Load dataset
file_path = os.path.join(
    base_dir, "data", "synthetic_campaigns.csv"
)

df = pd.read_csv(file_path)
df["date"] = pd.to_datetime(df["date"])

# Sort campaign data by date
df = df.sort_values(["campaign_id", "date"])

# Detect anomalies campaign-wise
results = []

for campaign_id, group in df.groupby("campaign_id"):

    group = group.copy()

    # Calculate rolling average using previous 7 days
    for metric in ["ctr", "conversions", "roas"]:

        group[f"{metric}_previous_avg"] = (
            group[metric]
            .shift(1)
            .rolling(window=7, min_periods=7)
            .mean()
        )

    # Detect decline compared with previous 7-day average
    group["CTR_Anomaly"] = (
        group["ctr"] < group["ctr_previous_avg"] * 0.80
    )

    group["Conversion_Anomaly"] = (
        group["conversions"]
        < group["conversions_previous_avg"] * 0.80
    )

    group["ROAS_Anomaly"] = (
        group["roas"] < group["roas_previous_avg"] * 0.80
    )

    # Create anomaly reason
    def get_reason(row):
        reasons = []

        if row["CTR_Anomaly"]:
            reasons.append("CTR Drop")

        if row["Conversion_Anomaly"]:
            reasons.append("Conversion Drop")

        if row["ROAS_Anomaly"]:
            reasons.append("ROAS Drop")

        return ", ".join(reasons) if reasons else "Normal"

    group["Anomaly_Reason"] = group.apply(
        get_reason, axis=1
    )

    results.append(group)

# Combine all campaign results
final_df = pd.concat(results, ignore_index=True)

# Filter anomaly records
anomalies = final_df[
    final_df["Anomaly_Reason"] != "Normal"
]

# Display results
print("\n===== AI CAMPAIGN ANOMALY DETECTION =====\n")

if anomalies.empty:
    print("No anomalies detected.")
else:
    print(
        anomalies[
            [
                "date",
                "campaign_id",
                "campaign_name",
                "ctr",
                "conversions",
                "roas",
                "Anomaly_Reason"
            ]
        ].to_string(index=False)
    )

# Save report
output_file = os.path.join(
    base_dir, "reports", "anomaly_report.csv"
)

anomalies.to_csv(output_file, index=False)

print("\nTotal anomalies detected:", len(anomalies))
print("Anomaly report saved successfully!")
