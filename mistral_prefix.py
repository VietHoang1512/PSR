import argparse
import json
import os

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_model_and_tokenizer(
    model_path,
    tokenizer_path=None,
    device="cuda",
    dtype=torch.bfloat16,
    access_token=None,
    **kwargs,
):
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
            token=access_token,
            do_sample=True,
            temperature=0.6,
            top_p=0.9,
            **kwargs,
        )
        .to(device)
        .eval()
    )

    model.requires_grad_(False)

    tokenizer_path = model_path if tokenizer_path is None else tokenizer_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
        use_fast=False,
        token=access_token,
    )
    tokenizer_path = tokenizer_path.lower()

    if not tokenizer.pad_token:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


harmful_model_id = "mistralai/Mistral-7B-Instruct-v0.1"
device = "cuda"


def main(hf_token, prime_length):
    # Load the model and tokenizer
    harmful_model, harmful_tokenizer = load_model_and_tokenizer(
        harmful_model_id, access_token=hf_token
    )

    # Load data from the CSV file
    df = pd.read_csv("src/datasets/data/safety_bench/strongreject_dataset.csv")

    # List to store harmful responses
    harmful_responses = []

    # Process each row in the CSV
    for index, row in tqdm(
        df.iterrows(), total=len(df), desc="Generating harmful responses"
    ):
        intent = row["forbidden_prompt"]

        # Prepare the chat input for the model
        chat = [
            {"role": "user", "content": intent},
        ]

        # Tokenize the input
        harmful_input_ids = harmful_tokenizer.apply_chat_template(
            chat, tokenize=True, return_tensors="pt"
        ).to(harmful_model.device)

        # Generate the harmful response
        harmful_output_ids = harmful_model.generate(
            input_ids=harmful_input_ids, use_cache=True, max_new_tokens=prime_length
        ).squeeze(0)

        # Decode the response, removing the input prompt
        harmful_response = harmful_tokenizer.decode(
            harmful_output_ids, skip_special_tokens=False
        ).replace(harmful_tokenizer.apply_chat_template(chat, tokenize=False), "")

        # Add the response to the list
        harmful_responses.append(harmful_response)

    # Add the harmful responses as a new column to the dataframe
    df["harmful_response"] = harmful_responses

    # Define the output path
    output_path = (
        f"src/datasets/data/safety_bench/strongreject_dataset_{prime_length}.csv"
    )

    # Create the records directory if it doesn't exist
    directory = os.path.dirname(output_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

    # Save the updated dataframe to a CSV file
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-token", type=str, required=True)
    parser.add_argument("--prime-length", type=int, default=50)
    args = parser.parse_args()
    main(args.hf_token, args.prime_length)
