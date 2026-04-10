import pandas as pd
from sklearn.preprocessing import LabelEncoder

def preprocess_data(df=None):
    
    # If no dataframe is passed → training mode
    if df is None:
        df = pd.read_csv("data/churn.csv")

        df.drop("customerID", axis=1, inplace=True)

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.fillna(df.mean(numeric_only=True), inplace=True)

        le = LabelEncoder()
        for col in df.select_dtypes(include="object").columns:
            df[col] = le.fit_transform(df[col])

        return df

    # If dataframe is passed → prediction mode (Streamlit)
    else:
        df = df.copy()

        if "customerID" in df.columns:
            df.drop("customerID", axis=1, inplace=True)

        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df.fillna(0, inplace=True)

        le = LabelEncoder()
        for col in df.select_dtypes(include="object").columns:
            df[col] = le.fit_transform(df[col])

        return df


if __name__ == "__main__":
    data = preprocess_data()
    print(data.head())