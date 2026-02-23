import numpy as np
import os
from pathlib import Path

PROJECT_ROOT = Path("/teamspace/studios/this_studio/telecom-churn-case-study")
SEQ_DIR = PROJECT_ROOT / "data/features/sequences/full"

def convert_npz_to_npy():
    for split in ["train", "val", "test"]:
        npz_path = SEQ_DIR / f"{split}_seq.npz"
        if npz_path.exists():
            print(f"Converting {npz_path}...")
            data = np.load(npz_path)
            
            # Extract X and y
            X = data['X']
            y = data['y']
            
            # Save as .npy
            X_npy_path = SEQ_DIR / f"X_{split}.npy"
            y_npy_path = SEQ_DIR / f"y_{split}.npy"
            
            np.save(X_npy_path, X)
            np.save(y_npy_path, y)
            
            print(f"Saved {X_npy_path} and {y_npy_path}")
        else:
            print(f"Warning: {npz_path} not found.")

if __name__ == "__main__":
    convert_npz_to_npy()
