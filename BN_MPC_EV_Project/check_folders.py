from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_SUMMARY = PROJECT_ROOT / "05_results" / "metrics" / "trip_summary.csv"
CLEAN_SUMMARY = PROJECT_ROOT / "05_results" / "metrics" / "clean_trip_summary.csv"

s = pd.read_csv(RAW_SUMMARY)
c = pd.read_csv(CLEAN_SUMMARY)

report = pd.DataFrame({
    "Before": s.groupby("Folder").size(),
    "After": c.groupby("Folder").size(),
    "Total_Min_Before": s.groupby("Folder")["Duration_min"].sum().round(1),
    "Total_Min_After": c.groupby("Folder")["Duration_min"].sum().round(1),
})
report["Kept_Pct"] = ((report["After"] / report["Before"]) * 100).round(1)

print("\n=== FOLDER-BY-FOLDER TRIP BREAKDOWN ===")
print(report.to_string())
print(f"\nTotal Before: {len(s)} | Total After: {len(c)}")