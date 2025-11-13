
# Titanic Dataset Cleaning and Preprocessing

## What was done:

1. Loaded the Titanic dataset and explored data types and missing values.
2. Handled missing values:
   - Filled missing 'Age' values with the median age.
   - Dropped 'Cabin' column due to many missing values.
   - Filled missing 'Embarked' values with the mode.
3. Encoded categorical features ('Sex' and 'Embarked') into numeric using Label Encoding.
4. Standardized numerical features: 'Age', 'Fare', 'SibSp', 'Parch'.
5. Visualized numerical features for outliers using boxplots.
6. Removed outliers based on the IQR method from the numerical features.
7. Saved the cleaned dataset as Titanic-Dataset-Cleaned.csv.

## Tools Used:
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

