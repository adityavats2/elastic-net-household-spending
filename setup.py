#!/usr/bin/env python3
"""
Setup script for ML Project 2
Downloads the required datasets from Google Drive.
"""

import gdown
import os

def download_file(url, output):
    """Download a file from Google Drive."""
    print(f"Downloading {output}...")
    gdown.download(url, output, quiet=False)

def main():
    # Ensure we're in the correct directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)

    download_file(
        "https://drive.google.com/uc?id=1qIDvkYR3XD2sePwT9BDwMEbjE8Wp7PDl",
        os.path.join(data_dir, "HouseholdSpend.csv"),
    )
    download_file(
        "https://drive.google.com/uc?id=1ou5Zc0ENprMCKjA-e-jDr2lBpZERKc44",
        os.path.join(data_dir, "DemoStats.csv"),
    )

    print("Data download complete!")

if __name__ == "__main__":
    main()
