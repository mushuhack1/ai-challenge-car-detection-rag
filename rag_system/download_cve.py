from datasets import load_dataset
import json

# Load and save last 200 CVE records
dataset = load_dataset("stasvinokur/cve-and-cwe-dataset-1999-2025", split="train")
last_200 = dataset.select(range(len(dataset)-200, len(dataset)))
last_200.to_json("rag_system/data/cve_data.json")
print(f"Downloaded {len(last_200)} CVE records")