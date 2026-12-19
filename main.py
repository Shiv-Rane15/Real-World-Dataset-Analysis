
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load Iris Dataset
columns = [
    "Sepal_Length",
    "Sepal_Width",
    "Petal_Length",
    "Petal_Width",
    "Species"
]

data = pd.read_csv(
    "iris.data",
    header=None,
    names=columns
)

# Basic information
print("IRIS DATASET ANALYSIS")
print("\nFirst 5 Records:")
print(data.head())

print("\nDataset Information:")
print(data.info())

print("\nDataset Shape:")
print(data.shape)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(data.duplicated().sum())

# Clean the dataset
data = data.dropna()
data = data.drop_duplicates()

# Statistical summary
print("\nStatistical Summary:")
print(data.describe())

# Species count
print("\nSpecies Count:")
print(data["Species"].value_counts())

# Grouping and aggregation
print("\nAverage Measurements by Species:")
print(data.groupby("Species").mean(numeric_only=True))

# Filtering
print("\nFlowers with Petal Length above 5:")
print(data[data["Petal_Length"] > 5])

# Sorting
print("\nSorted by Petal Length:")
print(data.sort_values("Petal_Length", ascending=False).head())

# Correlation analysis
print("\nCorrelation Matrix:")
print(data.select_dtypes(include=np.number).corr())

# Save cleaned dataset
data.to_csv("cleaned_iris.csv", index=False)

# Chart 1: Species Count
data["Species"].value_counts().plot(kind="bar")
plt.title("Number of Flowers by Species")
plt.xlabel("Species")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("species_count.png")
plt.close()

# Chart 2: Petal Length vs Petal Width
for species, group in data.groupby("Species"):
    plt.scatter(
        group["Petal_Length"],
        group["Petal_Width"],
        label=species
    )

plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.legend()
plt.tight_layout()
plt.savefig("petal_relationship.png")
plt.close()

# Chart 3: Average Petal Length
data.groupby("Species")["Petal_Length"].mean().plot(kind="bar")
plt.title("Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.tight_layout()
plt.savefig("average_petal_length.png")
plt.close()

# Final summary
with open("analysis_summary.txt", "w") as file:
    file.write("IRIS DATASET ANALYSIS SUMMARY\n")
    file.write(f"Total Records: {len(data)}\n")
    file.write(f"Total Species: {data['Species'].nunique()}\n")
    file.write(f"Missing Values: {data.isnull().sum().sum()}\n")
    file.write(f"Duplicate Records: {data.duplicated().sum()}\n")
    file.write("\nAverage Measurements:\n")
    file.write(data.groupby("Species").mean(numeric_only=True).to_string())

print("\nAnalysis Completed Successfully!")
print("Charts and summary files created.")
