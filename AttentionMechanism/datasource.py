import os
from datasets import load_dataset

# os.environ["HF_TOKEN"] = "" # YOUR TOKEN



# Folder where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

data_dir = os.path.join(script_dir, "data")
os.makedirs(data_dir, exist_ok=True)
file_path = os.path.join(data_dir, "stories.txt")

data = load_dataset("roneneldan/TinyStories", split="train", streaming=True)

with open(file_path, "w", encoding="utf-8") as f:
    for row in data.take(10000):   # first 10,000 stories
        f.write(row["text"] + "\n")

print("Saved at:", file_path)
print("Size:", round(os.path.getsize(file_path) / 1_000_000, 2), "MB")