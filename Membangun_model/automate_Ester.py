import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

def preprocess():

    # Folder root project
    base_dir = Path(__file__).resolve().parent.parent

    # Lokasi dataset
    dataset_path = base_dir / "train.csv" / "train.csv"

    # Cek apakah file ada
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan pada:\n{dataset_path}"
        )

    print(f"Dataset ditemukan: {dataset_path}")

    # Load dataset
    df = pd.read_csv(dataset_path)

    # Missing value handling
    df.fillna(0, inplace=True)

    # Encode kolom kategorikal
    encoder = LabelEncoder()

    categorical_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for col in categorical_columns:
        df[col] = encoder.fit_transform(df[col].astype(str))

    # Lokasi output
    output_path = (
        base_dir
        / "preprocessing"
        / "credit_score_preprocessed.csv"
    )

    # Simpan hasil preprocessing
    df.to_csv(output_path, index=False)

    print("\n=== PREPROCESSING BERHASIL ===")
    print(f"Jumlah baris : {df.shape[0]}")
    print(f"Jumlah kolom : {df.shape[1]}")
    print(f"File tersimpan di:\n{output_path}")

if __name__ == "__main__":
    preprocess()