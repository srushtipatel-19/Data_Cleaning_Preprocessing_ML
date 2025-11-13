
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
file_path = 'Titanic-Dataset.csv'
data = pd.read_csv(file_path)

# Handle missing values
# Age: fill with median
data['Age'].fillna(data['Age'].median(), inplace=True)

# Drop 'Cabin' column due to many missing values
data.drop(columns=['Cabin'], inplace=True)

# Embarked: fill missing with mode
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)

# Encoding categorical features
for col in ['Sex', 'Embarked']:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Normalize / Standardize numerical features
num_cols = ['Age', 'Fare', 'SibSp', 'Parch']
scaler = StandardScaler()
data[num_cols] = scaler.fit_transform(data[num_cols])

# Visualize outliers using boxplots
plt.figure(figsize=(15, 10))
for i, col in enumerate(num_cols, 1):
    plt.subplot(2, 2, i)
    sns.boxplot(x=data[col])
    plt.title(f'Boxplot of {col}')
plt.tight_layout()
plt.show()

# Remove outliers using IQR method
Q1 = data[num_cols].quantile(0.25)
Q3 = data[num_cols].quantile(0.75)
IQR = Q3 - Q1
outlier_filter = ~((data[num_cols] < (Q1 - 1.5 * IQR)) | (data[num_cols] > (Q3 + 1.5 * IQR))).any(axis=1)
data_cleaned = data[outlier_filter]

# Save cleaned data
cleaned_file_path = 'Titanic-Dataset-Cleaned.csv'
data_cleaned.to_csv(cleaned_file_path, index=False)
