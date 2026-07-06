import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def load_data(file_path="../dataset/ObesityDataSet_raw_and_data_sinthetic.csv"):
    """
    Load obesity dataset.
    """
    data = pd.read_csv(file_path)
    return data


def preprocess_data(data):
    """
    Perform data preprocessing:
    - Scale numerical features
    - Handle missing values
    - Convert binary columns
    - One-Hot Encode categorical variables
    """

    data = data.copy()

    # -----------------------------
    # Numerical Features
    # -----------------------------
    numerical_features = data.select_dtypes(
        include=["float64", "int64"]
    ).columns

    scaler = MinMaxScaler()

    data[numerical_features] = scaler.fit_transform(
        data[numerical_features]
    )

    # -----------------------------
    # Missing Values
    # -----------------------------
    for column in data.columns:

        if data[column].isnull().sum() > 0:

            if data[column].dtype == "object":

                data[column].fillna(
                    data[column].mode()[0],
                    inplace=True
                )

            else:

                data[column].fillna(
                    data[column].median(),
                    inplace=True
                )

    # -----------------------------
    # Binary Columns
    # -----------------------------
    binary_columns = [
        "family_history_with_overweight",
        "FAVC",
        "SMOKE",
        "SCC",
    ]

    for col in binary_columns:
        if col in data.columns:
            data[col] = data[col].astype(bool)

    # -----------------------------
    # One-Hot Encoding
    # -----------------------------
    categorical_columns = [
        "Gender",
        "CAEC",
        "CALC",
        "MTRANS",
    ]

    data = pd.get_dummies(
        data,
        columns=categorical_columns,
        drop_first=True,
    )

    return data