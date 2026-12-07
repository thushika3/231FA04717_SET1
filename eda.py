from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/set1_used_car_price.csv")

# Display initial records
print("\nFirst five records:")
print(df.head())

# Dataset shape
print("\nDataset Shape:", df.shape)

# Data types
print("\nDataset Information:")
df.info()

# Summary statistics
print("\nSummary Statistics:")
print(df.describe(include="all"))

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Target distribution
print("\nPrice Band Distribution:")
print(df["price_band"].value_counts())

Path("outputs").mkdir(exist_ok=True)

# Visualization 1: Price band distribution
order = ["budget", "mid_range", "premium"]

sns.countplot(
    data=df,
    x="price_band",
    order=order,
    color="steelblue"
)

plt.title("Price Band Distribution")
plt.xlabel("Price Category")
plt.ylabel("Number of Cars")
plt.tight_layout()
plt.savefig("outputs/price_distribution.png")
plt.show()

# Visualization 2: Vehicle age vs price band
sns.boxplot(
    data=df,
    x="price_band",
    y="vehicle_age_years",
    order=order,
    color="skyblue"
)

plt.title("Vehicle Age vs Price Band")
plt.xlabel("Price Category")
plt.ylabel("Vehicle Age in Years")
plt.tight_layout()
plt.savefig("outputs/age_vs_price.png")
plt.show()