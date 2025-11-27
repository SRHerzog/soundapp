#!/usr/bin/env python3
"""Process trumpet WAV files and save feature vectors to the database."""

import sys
from pathlib import Path
from src.soundapp.core import process_wav_file
from db_connection import get_db_connection


def save_feature_vector_to_db(feature_vector, tag, conn):
    """
    Save a single feature vector to the database.

    Args:
        feature_vector: numpy array of features
        tag: string tag for the feature vector
        conn: database connection
    """
    cursor = conn.cursor()

    # Convert numpy array to list for PostgreSQL
    fv_list = feature_vector.tolist()

    # Insert into database
    cursor.execute(
        "INSERT INTO features (fv, tag) VALUES (%s, %s)",
        (fv_list, tag)
    )

    cursor.close()


def process_trumpet_files():
    """Find all trumpet files and process them."""

    # Define the data directory
    data_dir = Path("data")

    if not data_dir.exists():
        print(f"Error: Data directory '{data_dir}' not found", file=sys.stderr)
        return False

    # Find all trumpet files
    trumpet_files = []
    for wav_file in data_dir.glob("*.wav"):
        filename = wav_file.name.lower()
        # Check if file contains trumpet-related keywords
        if any(keyword in filename for keyword in ["trumpet", "trmpt"]):
            trumpet_files.append(wav_file)

    if not trumpet_files:
        print("No trumpet files found in the data directory")
        return False

    print(f"Found {len(trumpet_files)} trumpet files")
    print()

    # Connect to database
    try:
        conn = get_db_connection()
        print("Connected to database")
    except Exception as e:
        print(f"Error connecting to database: {e}", file=sys.stderr)
        return False

    total_vectors = 0

    try:
        # Process each trumpet file
        for wav_file in trumpet_files:
            print(f"Processing: {wav_file.name}")

            try:
                # Extract feature vectors
                feature_vectors = process_wav_file(wav_file)

                # Save each feature vector to the database
                for fv in feature_vectors:
                    save_feature_vector_to_db(fv, "trumpet", conn)
                    total_vectors += 1

                # Commit after each file
                conn.commit()
                print(f"  -> Saved {len(feature_vectors)} feature vectors")

            except Exception as e:
                print(f"  -> Error processing {wav_file.name}: {e}", file=sys.stderr)
                continue

        print()
        print(f"Successfully processed {len(trumpet_files)} files")
        print(f"Total feature vectors saved: {total_vectors}")

        # Close database connection
        conn.close()
        return True

    except Exception as e:
        print(f"Error during processing: {e}", file=sys.stderr)
        conn.rollback()
        conn.close()
        return False


if __name__ == "__main__":
    success = process_trumpet_files()
    sys.exit(0 if success else 1)
