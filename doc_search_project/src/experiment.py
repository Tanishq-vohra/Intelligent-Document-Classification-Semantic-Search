from datasets import load_dataset, ClassLabel
import torch
from transformers import BertTokenizer
import time

# Load AG News dataset from CSV
dataset = load_dataset(
    "csv",
    data_files={
        "train": "data/train.csv",
        "test": "data/test.csv"
    }
)

# Rename the column
dataset = dataset.rename_column("Class Index", "label")

# Cast the label column to ClassLabel with the correct names
# AG News classes: 1=World, 2=Sports, 3=Business, 4=Sci/Tech
class_names = ["World", "Sports", "Business", "Sci/Tech"]
dataset = dataset.cast_column("label", ClassLabel(names=class_names))

print(f"Train samples: {len(dataset['train'])}")
print(f"Test samples: {len(dataset['test'])}")
print(f"Classes: {dataset['train'].features['label'].names}")

# Take a small subset for quick experiments
train_data = dataset['train'].select(range(1000))
test_data = dataset['test'].select(range(200))

print(f"\nSubset sizes:")
print(f"Train subset: {len(train_data)}")
print(f"Test subset: {len(test_data)}")