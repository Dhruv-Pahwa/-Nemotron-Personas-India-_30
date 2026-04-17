from datasets import load_dataset
import json

dataset = load_dataset(
    "nvidia/Nemotron-Personas-India",
    split="en_IN",
    streaming=True
)

state_samples = {}
limit_per_state = 30

for row in dataset:
    state = row.get("state")

    if state:
        if state not in state_samples:
            state_samples[state] = []

        if len(state_samples[state]) < limit_per_state:
            state_samples[state].append(row)

    # stop when all states have 30
    if len(state_samples) >= 36 and all(len(v) >= 30 for v in state_samples.values()):
        break

# flatten
final_data = []
for rows in state_samples.values():
    final_data.extend(rows)

# save as JSON
with open("final_dataset_30_per_state.json", "w", encoding="utf-8") as f:
    json.dump(final_data, f, indent=2, ensure_ascii=False)

print(f"Total rows collected: {len(final_data)}")