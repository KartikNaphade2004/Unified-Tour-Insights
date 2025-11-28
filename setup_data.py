"""
Setup script to initialize data files from samples.
Run this to set up the initial data structure.
"""

import os
import shutil

def setup_data():
    """Copy sample data files to main data files."""
    data_dir = "data"
    
    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)
    
    # Copy sample items
    if os.path.exists("data/sample_items.csv") and not os.path.exists("data/items.csv"):
        shutil.copy("data/sample_items.csv", "data/items.csv")
        print("Created data/items.csv from sample")
    
    # Copy sample reviews
    if os.path.exists("data/sample_reviews.csv") and not os.path.exists("data/reviews.csv"):
        shutil.copy("data/sample_reviews.csv", "data/reviews.csv")
        print("Created data/reviews.csv from sample")
    
    print("Data setup complete!")

if __name__ == "__main__":
    setup_data()

