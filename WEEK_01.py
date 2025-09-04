import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Load the dataset
try:
    df = pd.read_csv('MultipleFiles/data_core.csv')
except FileNotFoundError:
    print("Error: 'MultipleFiles/data_core.csv' not found. Please ensure the file is in the correct directory.")
    exit()

print("Original DataFrame Head:")
print(df.head())
print("\nOriginal DataFrame Info:")
df.info()

# --- 1. Data Cleaning & Preprocessing ---

print("\n--- Data Cleaning & Preprocessing ---")

# 1.1 Handle Missing Values
print("\nHandling Missing Values...")
print("Missing values before handling:")
print(df.isnull().sum())

# For numerical columns, fill with median (robust to outliers)
numerical_cols = ['Temparature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous']
for col in numerical_cols:
    if df[col].isnull().any():
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print(f"Filled missing values in '{col}' with median: {median_val}")

# For categorical columns, fill with mode
categorical_cols = ['Soil Type', 'Crop Type', 'Fertilizer Name']
for col in categorical_cols:
    if df[col].isnull().any():
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)
        print(f"Filled missing values in '{col}' with mode: {mode_val}")

print("\nMissing values after handling:")
print(df.isnull().sum())

# 1.2 Handle Outliers
print("\nHandling Outliers (using IQR method for numerical columns)...")

for col in numerical_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify outliers
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    if not outliers.empty:
        print(f"Found {len(outliers)} outliers in '{col}'.")
        # Option 1: Cap/Floor outliers (replace with bounds)
        df[col] = np.where(df[col] < lower_bound, lower_bound, df[col])
        df[col] = np.where(df[col] > upper_bound, upper_bound, df[col])
        print(f"Outliers in '{col}' capped/floored to [{lower_bound:.2f}, {upper_bound:.2f}].")
    else:
        print(f"No significant outliers found in '{col}'.")

# 1.3 Normalize Pollutant Measurements (Nitrogen, Potassium, Phosphorous)
print("\nNormalizing pollutant measurements (Nitrogen, Potassium, Phosphorous) using Min-Max Scaling...")

pollutant_cols = ['Nitrogen', 'Potassium', 'Phosphorous']
scaler = MinMaxScaler()
df[pollutant_cols] = scaler.fit_transform(df[pollutant_cols])

print("Normalized pollutant measurements (first 5 rows):")
print(df[pollutant_cols].head())

# 1.4 Merge Environmental and Weather Datasets
# This step requires an external weather dataset.
# For demonstration, let's create a dummy weather dataset.
# In a real scenario, you would load your actual weather_data.csv
print("\nMerging environmental and (dummy) weather datasets...")

# Create a dummy weather DataFrame
# Assuming 'Crop Type' can serve as a common key for a simplified merge
# In a real scenario, you'd likely have 'Date' or 'Location' as keys
dummy_weather_data = {
    'Crop Type': df['Crop Type'].unique(),
    'Avg_Wind_Speed': np.random.uniform(5, 20, len(df['Crop Type'].unique())),
    'Precipitation_mm': np.random.uniform(0, 50, len(df['Crop Type'].unique()))
}
weather_df = pd.DataFrame(dummy_weather_data)

# Merge the main DataFrame with the dummy weather DataFrame
# Using a left merge to keep all rows from the original df
df = pd.merge(df, weather_df, on='Crop Type', how='left')

print("DataFrame after merging with dummy weather data (first 5 rows):")
print(df.head())
print("\nMerged DataFrame Info:")
df.info()


# --- 2. Perform Exploratory Data Analysis (EDA) ---

print("\n--- Exploratory Data Analysis (EDA) ---")

# 2.1 Identify Patterns, Correlations (Pollutants vs. Weather Conditions)

print("\nDescriptive Statistics for Numerical Columns:")
print(df[numerical_cols + ['Avg_Wind_Speed', 'Precipitation_mm']].describe())

print("\nCorrelation Matrix (Pollutants vs. Weather Conditions):")
# Select relevant numerical columns for correlation
correlation_cols = ['Temparature', 'Humidity', 'Moisture', 'Nitrogen', 'Potassium', 'Phosphorous', 'Avg_Wind_Speed', 'Precipitation_mm']
correlation_matrix = df[correlation_cols].corr()
print(correlation_matrix)

# Grouped Analysis: Average pollutant levels by Soil Type and Crop Type
print("\nAverage Pollutant Levels by Soil Type:")
print(df.groupby('Soil Type')[pollutant_cols].mean())

print("\nAverage Pollutant Levels by Crop Type:")
print(df.groupby('Crop Type')[pollutant_cols].mean())

# 2.2 Visualize Trends

print("\n--- Visualizing Trends ---")

# Set style for plots
sns.set_style("whitegrid")
plt.figure(figsize=(18, 12))

# Histograms for numerical features
for i, col in enumerate(numerical_cols):
    plt.subplot(3, 3, i + 1)
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# Box plots of pollutants by Soil Type
plt.figure(figsize=(15, 5))
for i, col in enumerate(pollutant_cols):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(x='Soil Type', y=col, data=df)
    plt.title(f'{col} by Soil Type')
    plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Box plots of pollutants by Crop Type
plt.figure(figsize=(18, 6))
for i, col in enumerate(pollutant_cols):
    plt.subplot(1, 3, i + 1)
    sns.boxplot(x='Crop Type', y=col, data=df)
    plt.title(f'{col} by Crop Type')
    plt.xticks(rotation=90, ha='right')
plt.tight_layout()
plt.show()

# Scatter plots: Pollutants vs. Environmental Conditions
plt.figure(figsize=(18, 6))
plt.subplot(1, 3, 1)
sns.scatterplot(x='Temparature', y='Nitrogen', data=df, hue='Crop Type', alpha=0.7)
plt.title('Nitrogen vs. Temperature')

plt.subplot(1, 3, 2)
sns.scatterplot(x='Humidity', y='Potassium', data=df, hue='Crop Type', alpha=0.7)
plt.title('Potassium vs. Humidity')

plt.subplot(1, 3, 3)
sns.scatterplot(x='Moisture', y='Phosphorous', data=df, hue='Crop Type', alpha=0.7)
plt.title('Phosphorous vs. Moisture')
plt.tight_layout()
plt.show()

# Heatmap of correlations
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
plt.title('Correlation Matrix of Environmental and Pollutant Variables')
plt.show()

# Pairplot for a quick overview of relationships (can be slow for many columns)
# sns.pairplot(df[correlation_cols])
# plt.suptitle('Pair Plot of Environmental and Pollutant Variables', y=1.02)
# plt.show()

print("\nEDA complete. Visualizations generated.")