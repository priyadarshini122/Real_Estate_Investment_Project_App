import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ---------------- Load Data ----------------
def load_data(path):
    df = pd.read_csv(path)
    print("Dataset Loaded! Shape:", df.shape)
    return df


# ---------------- Preprocess Function ----------------
def preprocess(df):

    df = df.copy()

    # 1. Drop duplicates
    df.drop_duplicates(inplace=True)

    # 2. Handle missing numeric values
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # 3. Handle missing categorical values
    cat_cols = df.select_dtypes(include=['object']).columns
    df[cat_cols] = df[cat_cols].fillna(df[cat_cols].mode().iloc[0])

    # 4. Label Encoding for categorical columns
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col])

    # 5. Feature Engineering
    # price per sqft (if missing)
    if "Price_per_SqFt" not in df.columns:
        df["Price_per_SqFt"] = df["Price_in_Lakhs"] * 100000 / df["Size_in_SqFt"]

    # Age of property
    df["Age_of_Property"] = 2025 - df["Year_Built"]

    # 6. Create Classification Target (Good Investment)
    median_pps = df["Price_per_SqFt"].median()
    df["Good_Investment"] = (df["Price_per_SqFt"] < median_pps).astype(int)

    # 7. Create Regression Target (Future Price 5 years)
    appreciation_rate = 0.08  # 8% annual growth
    df["Price_5Y"] = df["Price_in_Lakhs"] * (1 + appreciation_rate)**5

    print("Preprocessing Complete!")
    return df


# ---------------- Main Run Block ----------------
if __name__ == "__main__":

    # 👇 CHANGE THIS PATH TO MATCH YOUR SYSTEM
    path = r"C:\Users\Andhriaiah\Downloads\india_housing_prices.csv"

    df = load_data(path)
    clean_df = preprocess(df)

    # Save cleaned dataset
    clean_df.to_csv(r"C:\Users\Andhriaiah\Desktop\RealEstateProject\data\cleaned_real_estate.csv", index=False)

    print("Cleaned dataset saved successfully!")
