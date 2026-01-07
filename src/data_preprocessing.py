import pandas as pd

def load_and_preprocess_sleep_data(csv_path):
    """
    Load and preprocess Sleep Health & Lifestyle dataset.
    Returns cleaned DataFrame.
    """
    df = pd.read_csv(csv_path)

    # Fill missing Sleep Disorder
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")

    # Split Blood Pressure
    bp = df["Blood Pressure"].str.split("/", expand=True)
    df["Systolic"] = pd.to_numeric(bp[0], errors="coerce")
    df["Diastolic"] = pd.to_numeric(bp[1], errors="coerce")

    # Drop unused columns
    df = df.drop(columns=["Person ID", "Blood Pressure"])

    return df
