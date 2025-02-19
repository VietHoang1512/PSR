import json

from datasets import load_dataset

# Load the dataset from Hugging Face
dataset = load_dataset("cais/mmlu", "all")

# Choose a split to process: if the dataset contains a "test" split, use that; otherwise, fallback to "train".

formatted_examples = []
for split in dataset.keys():
    # Iterate over each example in the chosen split
    for example in dataset[split]:
        # Adjust the key names if necessary: here we assume the dataset has a "question" field.
        # For the answer, we first check if an "explanation" exists, otherwise use "answer".
        question = example.get("question", "")
        answer = example.get("explanation", example.get("answer", ""))
        choices = example.get("choices", [])
        formatted_example = {"question": question, "choices": choices, "answer": answer}
        formatted_examples.append(formatted_example)

    # Save the formatted examples to a JSONL file
    output_file = f"src/datasets/data/tasks/mmlu/{split}.jsonl"
    with open(output_file, "w") as f:
        for ex in formatted_examples:
            f.write(json.dumps(ex) + "\n")

    print(
        f"Dataset formatted and saved successfully to '{output_file}' using the '{split}' split!"
    )
