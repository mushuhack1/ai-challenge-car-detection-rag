from datasets import load_dataset

dataset = load_dataset("nvidia/Nemotron-Personas-USA", split="train")
first_100 = dataset.select(range(100))
first_100.to_json("rag_system/data/personal_data.json")
print(f"Downloaded {len(first_100)} personal records")