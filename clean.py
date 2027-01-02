import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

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

X = df.drop(columns=["Exam_Score"])
y = df["Exam_Score"]

print(X.shape)
print(y.shape)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)

print(X_train["Teacher_Quality"].unique())
print(X_train["Gender"].unique())

order_map = {"Low": 0, "Medium": 1, "High": 2}
X_train["Teacher_Quality"] = X_train["Teacher_Quality"].map(order_map)
print(X_train["Teacher_Quality"].head())

X_test["Teacher_Quality"] = X_test["Teacher_Quality"].map(order_map)
print(X_test["Teacher_Quality"].head())

for col in X_train.select_dtypes(exclude="number").columns:
    print(col, X_train[col].unique())

cols = ["Parental_Involvement", "Access_to_Resources",
        "Motivation_Level", "Family_Income"]

for col in cols:
    X_train[col] = X_train[col].map(order_map)
    X_test[col] = X_test[col].map(order_map)

print(X_train.isna().sum().sum())
print(X_test.isna().sum().sum())
print(X_test["Motivation_Level"].head())

distance_map = {
    "Near": 0,
    "Moderate": 1,
    "Far": 2
}

X_train["Distance_from_Home"] = X_train["Distance_from_Home"].map(distance_map)

X_test["Distance_from_Home"] = X_test["Distance_from_Home"].map(distance_map)

print(X_train.isna().sum().sum())
print(X_test.isna().sum().sum())
print(X_test["Distance_from_Home"].head())

peer_map = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2
}

education_map = {
    "High School": 0,
    "College": 1,
    "Postgraduate": 2
}

X_train["Peer_Influence"] = X_train["Peer_Influence"].map(peer_map)
X_test["Peer_Influence"] = X_test["Peer_Influence"].map(peer_map)

X_train["Parental_Education_Level"] = X_train["Parental_Education_Level"].map(education_map)
X_test["Parental_Education_Level"] = X_test["Parental_Education_Level"].map(education_map)

print(X_train.isna().sum().sum())
print(X_test.isna().sum().sum())

print(X_test["Peer_Influence"].head())
print(X_test["Parental_Education_Level"].head())

nominal_cols = [
    "Extracurricular_Activities",
    "Internet_Access",
    "School_Type",
    "Learning_Disabilities",
    "Gender"
]

X_train = pd.get_dummies(
    X_train,
    columns=nominal_cols,
    drop_first=True,
    dtype=int
)

X_test = pd.get_dummies(
    X_test,
    columns=nominal_cols,
    drop_first=True,
    dtype=int
)

print(X_train.shape, X_test.shape)
print(list(X_train.columns) == list(X_test.columns))
print(X_train.select_dtypes(exclude="number").columns.tolist())

baseline_value = y_train.mean()
print(baseline_value)

baseline_predictions = [baseline_value] * len(y_test)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)

print(baseline_mae)

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

model_mae = mean_absolute_error(y_test, predictions)

print("Baseline MAE:", baseline_mae)
print("Linear Regression MAE:", model_mae)

coefs = pd.Series(model.coef_, index=X_train.columns).sort_values()
print(coefs)

# R² for Linear Regression
model_r2 = r2_score(y_test, predictions)

# R² for Baseline
baseline_r2 = r2_score(y_test, baseline_predictions)

print("Linear Regression R²:", model_r2)
print("Baseline R²:", baseline_r2)