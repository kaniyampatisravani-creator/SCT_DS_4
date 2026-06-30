import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
df = pd.read_csv("traffic_accidents.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# Data Cleaning
# Remove duplicate rows
df.drop_duplicates(inplace=True)

# Fill missing categorical values
categorical_columns = [
    'weather_condition',
    'lighting_condition',
    'roadway_surface_cond',
    'prim_contributory_cause',
    'traffic_control_device'
]

for col in categorical_columns:
    df[col] = df[col].fillna("Unknown")

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ==========================
# Visualization 1
# Weather Conditions
# ==========================

plt.figure(figsize=(10,5))
sns.countplot(
    y='weather_condition',
    data=df,
    order=df['weather_condition'].value_counts().index[:10]
)
plt.title("Top Weather Conditions During Accidents")
plt.xlabel("Number of Accidents")
plt.ylabel("Weather Condition")
plt.tight_layout()
plt.savefig("weather_condition.png")
plt.show()

# ==========================
# Visualization 2
# Road Surface Condition
# ==========================

plt.figure(figsize=(10,5))
sns.countplot(
    y='roadway_surface_cond',
    data=df,
    order=df['roadway_surface_cond'].value_counts().index
)
plt.title("Road Surface Conditions")
plt.tight_layout()
plt.savefig("road_surface_condition.png")
plt.show()

# ==========================
# Visualization 3
# Lighting Condition
# ==========================

plt.figure(figsize=(10,5))
sns.countplot(
    y='lighting_condition',
    data=df,
    order=df['lighting_condition'].value_counts().index
)
plt.title("Lighting Conditions During Accidents")
plt.tight_layout()
plt.savefig("lighting_condition.png")
plt.show()

# ==========================
# Visualization 4
# Accidents by Hour
# ==========================

plt.figure(figsize=(10,5))
sns.countplot(x='crash_hour', data=df)
plt.title("Accidents by Hour of Day")
plt.xlabel("Hour")
plt.ylabel("Number of Accidents")
plt.tight_layout()
plt.savefig("crash_hour.png")
plt.show()

# ==========================
# Visualization 5
# Top Contributing Causes
# ==========================

plt.figure(figsize=(10,6))
sns.countplot(
    y='prim_contributory_cause',
    data=df,
    order=df['prim_contributory_cause'].value_counts().index[:10]
)
plt.title("Top 10 Contributing Causes of Accidents")
plt.tight_layout()
plt.savefig("contributing_causes.png")
plt.show()

# ==========================
# Correlation Heatmap
# ==========================

numeric_df = df.select_dtypes(include='number')

plt.figure(figsize=(8,6))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()
