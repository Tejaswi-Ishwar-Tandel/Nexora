
import os
import hashlib
from collections import defaultdict

dataset_path = "Dataset"

hashes = defaultdict(list)

for category in ["Healthy", "Defect"]:

    folder = os.path.join(dataset_path, category)

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            path = os.path.join(folder, filename)

            with open(path, "rb") as file:
                file_hash = hashlib.sha256(file.read()).hexdigest()

            hashes[file_hash].append((category, filename))

print("Checking duplicate images...\n")

duplicates = 0

for file_hash, files in hashes.items():

    if len(files) > 1:
        duplicates += 1
        print("Duplicate group:", files)

if duplicates == 0:
    print("No exact duplicate images found!")

else:
    print("Duplicate groups found:", duplicates)
