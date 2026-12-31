import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("data/StudentPerformanceFactors.csv")

print(f"Before clipping max of Exam_Sore: {df["Exam_Score"].max()}")

df["Exam_Score"] = df["Exam_Score"].clip(lower=0, upper=100)

print(f"After clipping max of Exam_Sore: {df["Exam_Score"].max()}")


print("Dropping missing rows.....")
df = df.dropna(axis=0, how="any", subset=["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"])
print("Drop complete.")


print(f"New shape: {df.shape}")

print("-"*6 + "INFO" + "-"*6)
print(df.info())

numeric_df = df.select_dtypes(include="number")
print(numeric_df.head())

print(numeric_df.corr())

plt.figure(figsize=(8, 6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.savefig("heatmap.png")