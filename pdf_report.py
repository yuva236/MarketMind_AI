
import pandas as pd
import os
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)

# Project base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REPORT_DIR = os.path.join(BASE_DIR, "reports")
DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_campaigns.csv")

def generate_pdf_report():

    # Load campaign dataset
    df = pd.read_csv(DATA_PATH)

    # Aggregate campaign performance
    campaign_summary = df.groupby(
        ["campaign_id", "campaign_name", "platform"]
    ).agg({
        "impressions": "sum",
        "clicks": "sum",
        "spend": "sum",
        "conversions": "sum",
        "revenue": "sum"
    }).reset_index()

    campaign_summary["CTR"] = (
        campaign_summary["clicks"] /
        campaign_summary["impressions"] * 100
    )

    campaign_summary["CPA"] = (
        campaign_summary["spend"] /
        campaign_summary["conversions"]
    )

    campaign_summary["ROAS"] = (
        campaign_summary["revenue"] /
        campaign_summary["spend"]
    )

    # PDF output path
    pdf_path = os.path.join(
        REPORT_DIR,
        "MarketMind_AI_Campaign_Report.pdf"
    )

    document = SimpleDocTemplate(
        pdf_path,
        pagesize=A4,
        rightMargin=35,
        leftMargin=35,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#4338CA"),
        spaceAfter=15
    )

    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#4338CA"),
        spaceBefore=15,
        spaceAfter=10
    )

    story = []

    # Report title
    story.append(Paragraph(
        "MarketMind AI",
        title_style
    ))

    story.append(Paragraph(
        "AI-Driven Performance Marketing and Campaign Optimization System",
        styles["Normal"]
    ))

    story.append(Spacer(1, 15))

    story.append(Paragraph(
        f"Report Generated: {datetime.now().strftime('%d-%m-%Y %H:%M')}",
        styles["Normal"]
    ))

    story.append(Spacer(1, 20))

    # Overall campaign summary
    story.append(Paragraph(
        "1. Overall Campaign Performance",
        heading_style
    ))

    total_spend = df["spend"].sum()
    total_conversions = df["conversions"].sum()
    total_revenue = df["revenue"].sum()
    total_impressions = df["impressions"].sum()
    total_clicks = df["clicks"].sum()

    overall_ctr = total_clicks / total_impressions * 100
    overall_roas = total_revenue / total_spend

    kpi_data = [
        ["Metric", "Value"],
        ["Total Impressions", f"{total_impressions:,.0f}"],
        ["Total Clicks", f"{total_clicks:,.0f}"],
        ["Total Spend", f"Rs. {total_spend:,.2f}"],
        ["Total Conversions", f"{total_conversions:,.0f}"],
        ["Total Revenue", f"Rs. {total_revenue:,.2f}"],
        ["Overall CTR", f"{overall_ctr:.2f}%"],
        ["Overall ROAS", f"{overall_roas:.2f}"]
    ]

    kpi_table = Table(
        kpi_data,
        colWidths=[250, 230]
    )

    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338CA")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT")
    ]))

    story.append(kpi_table)

    # Campaign-wise performance
    story.append(Paragraph(
        "2. Campaign-wise Performance",
        heading_style
    ))

    campaign_data = [[
        "Campaign",
        "Platform",
        "Spend",
        "Conversions",
        "CTR",
        "ROAS"
    ]]

    for _, row in campaign_summary.iterrows():

        campaign_data.append([
            row["campaign_id"],
            row["platform"],
            f"{row['spend']:,.0f}",
            f"{row['conversions']:,.0f}",
            f"{row['CTR']:.2f}%",
            f"{row['ROAS']:.2f}"
        ])

    campaign_table = Table(
        campaign_data,
        colWidths=[75, 75, 85, 85, 65, 65]
    )

    campaign_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338CA")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (2, 1), (-1, -1), "RIGHT")
    ]))

    story.append(campaign_table)

    # Marketing insights
    story.append(Paragraph(
        "3. Marketing Insights",
        heading_style
    ))

    best_campaign = campaign_summary.loc[
        campaign_summary["ROAS"].idxmax()
    ]

    worst_campaign = campaign_summary.loc[
        campaign_summary["ROAS"].idxmin()
    ]

    story.append(Paragraph(
        f"Best Performing Campaign: {best_campaign['campaign_name']} "
        f"(ROAS: {best_campaign['ROAS']:.2f})",
        styles["Normal"]
    ))

    story.append(Spacer(1, 8))

    story.append(Paragraph(
        f"Lowest ROAS Campaign: {worst_campaign['campaign_name']} "
        f"(ROAS: {worst_campaign['ROAS']:.2f})",
        styles["Normal"]
    ))

    # ML evaluation results
    story.append(Paragraph(
        "4. Machine Learning Model Evaluation",
        heading_style
    ))

    evaluation_path = os.path.join(
        REPORT_DIR,
        "model_evaluation.csv"
    )

    if os.path.exists(evaluation_path):

        evaluation_df = pd.read_csv(evaluation_path)

        evaluation_data = [["Metric", "Value"]]

        for _, row in evaluation_df.iterrows():
            evaluation_data.append([
                str(row["Metric"]),
                f"{float(row['Value']):.4f}"
            ])

        evaluation_table = Table(
            evaluation_data,
            colWidths=[250, 230]
        )

        evaluation_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338CA")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 8)
        ]))

        story.append(evaluation_table)

    else:
        story.append(Paragraph(
            "Model evaluation data is not available.",
            styles["Normal"]
        ))

    # Project limitation
    story.append(Paragraph(
        "5. Project Scope and Limitations",
        heading_style
    ))

    story.append(Paragraph(
        "This project uses a synthetic campaign dataset for analysis. "
        "Anomaly detection and AI recommendations are rule-based. "
        "Creative analysis compares numerical performance by creative type. "
        "The Random Forest model estimates conversions using historical "
        "campaign metrics and does not forecast future conversions.",
        styles["Normal"]
    ))

    # Build PDF
    document.build(story)

    return pdf_path


if __name__ == "__main__":

    output_file = generate_pdf_report()

    print("PDF Report Generated Successfully!")
    print("File Location:", output_file)
