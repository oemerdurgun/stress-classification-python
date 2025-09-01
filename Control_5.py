# This script loads a pickled dataset containing feature matrix X, labels y, and subject IDs from WESAD.
# It prints the main structure and summary statistics: key names, shapes, sample values, subject distribution, and label counts.
# Useful for quickly inspecting the output of your data preparation pipeline.

import pickle
import numpy as np

output_path = r"C:\Users\omerd\Desktop\master thesis\WESAD\Codes4\dataframe_wrist_Xy_1234class_perso.pkl"

with open(output_path, "rb") as f:
    data = pickle.load(f)

print("Keys:", data.keys())
X = data["X"]
y = data["y"]
subjects = data["subjects"]

print("X shape:", X.shape)
print("y shape:", y.shape)
print("subjects shape:", subjects.shape)
print("Example X row:", X[0])
print("Example y:", y[0])
print("First 10 subjects:", subjects[:10])
print("Unique subjects:", np.unique(subjects))
print("Label distribution:", {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))})
