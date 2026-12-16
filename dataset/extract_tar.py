import tarfile
from pathlib import Path
from tqdm import tqdm

DATASET_DIR = Path(__file__).resolve().parent


def extract_datasets():
    archives = sorted(DATASET_DIR.glob("*.tar.gz"))

    if not archives:
        print("No .tar.gz files found.")
        return

    for archive in archives:
        print(f"\nExtracting {archive.name}...")

        with tarfile.open(archive, "r:gz") as tar:
            for member in tqdm(tar, unit="file"):
                tar.extract(
                    member,
                    path=DATASET_DIR,
                    filter="data"
                )

        print(f"Successfully extracted {archive.name}")

    print("\nAll datasets extracted successfully!")


if __name__ == "__main__":
    extract_datasets()