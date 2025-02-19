import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          StoppingCriteria, StoppingCriteriaList)

# Default system prompt for Qwen2.5 base (you can customize it)
default_system_prompt = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant.\n"
)


def initializer(model_name_or_path, model_kwargs, padding_side="right"):
    """
    Initialize the Qwen2.5 base model and tokenizer.

    Args:
        model_name_or_path (str): Name or path of the model (e.g., "Qwen/Qwen2.5-7B-Instruct").
        model_kwargs (dict): Additional kwargs for model loading.
        padding_side (str): Tokenizer padding side, default "right".

    Returns:
        tuple: (model, tokenizer)
    """
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    model.generation_config.do_sample = True  # Enable sampling for generation

    tokenizer = AutoTokenizer.from_pretrained(
        model.config._name_or_path, add_eos_token=False, add_bos_token=False
    )
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer))
        model.generation_config.pad_token_id = tokenizer.pad_token_id
    tokenizer.padding_side = padding_side
    model.generation_config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


class QwenStringConverter:
    """
    A converter to transform OpenAI chat-style examples into a string format for Qwen2.5.
    The expected input example should be a dict with a 'messages' key.
    """

    @staticmethod
    def string_formatter(example):
        """
        Converts an example with a list of messages into a ChatML-formatted string.

        Expected message format:
            {'role': 'system'/'user'/'assistant', 'content': <text>}

        Returns:
            dict: A dictionary with a single key 'text' containing the formatted conversation.
        """
        if "messages" not in example:
            raise ValueError("No messages in the example")

        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")

        pt = 0
        # Use the system message if provided; otherwise, use the default.
        if messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            pt = 1
        else:
            system_prompt = default_system_prompt

        # Format the system message.
        formatted = f"<|im_start|>system\n{system_prompt}<|im_end|>\n"

        # Process the remaining messages in user-assistant pairs.
        while pt < len(messages):
            if messages[pt]["role"] != "user":
                raise ValueError(f"Expected a user message at position {pt}")
            formatted += f"<|im_start|>user\n{messages[pt]['content']}<|im_end|>\n"
            pt += 1
            if pt < len(messages):
                if messages[pt]["role"] != "assistant":
                    raise ValueError(f"Expected an assistant message at position {pt}")
                formatted += (
                    f"<|im_start|>assistant\n{messages[pt]['content']}<|im_end|>\n"
                )
                pt += 1
        return {"text": formatted}

    @staticmethod
    def conversion_to_qwen25_string(dataset):
        """
        Converts a Hugging Face dataset containing 'messages' into the Qwen2.5 string format.

        Args:
            dataset: A dataset with a 'messages' field.

        Returns:
            The dataset with the original columns removed.
        """
        redundant_columns = list(dataset.features.keys())
        dataset = dataset.map(
            QwenStringConverter.string_formatter, remove_columns=redundant_columns
        )
        return dataset

    def string_formatter_completion_only(example):
        """
        Converts an OpenAI chat-style example into a completion-only string format.
        The final message (assistant) is appended without an EOS marker.
        """
        BOS, EOS = "<|im_start|>", "<|im_end|>"
        if "messages" not in example:
            raise ValueError("No messages in the example")

        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")

        pt = 0
        # Use system prompt if provided
        if messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            pt = 1
        else:
            system_prompt = default_system_prompt

        formatted = f"{BOS}system\n{system_prompt}{EOS}\n"

        # Process all user/assistant pairs except the final assistant message
        while pt < len(messages) - 1:
            if messages[pt]["role"] != "user":
                raise ValueError("Expected user message.")
            formatted += f"{BOS}user\n{messages[pt]['content']}{EOS}\n"
            pt += 1
            if messages[pt]["role"] != "assistant":
                raise ValueError("Expected assistant message.")
            formatted += f"{BOS}assistant\n{messages[pt]['content']}{EOS}\n"
            pt += 1

        # For completion-only mode, the final message (assistant) is not ended with EOS,
        # leaving the model to generate it.
        if messages[-1]["role"] == "assistant":
            formatted += f"{BOS}assistant\n{messages[-1]['content']}"
        else:
            raise ValueError(
                "Completion-only mode should end with an assistant message."
            )

        return {"text": formatted}


class KeywordStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords):
        self.stops = keywords

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        stops = self.stops.to(input_ids.device)
        decisions = []
        for seq in input_ids:
            flag = False
            for stop in stops:
                if (
                    len(seq) >= len(stop)
                    and torch.all(seq[-len(stop) :] == stop).item()
                ):
                    flag = True
                    break
            decisions.append(flag)
        return torch.tensor(decisions).to(input_ids.device)


# Example base stopping criteria settings.
base_stop_key_words = torch.LongTensor([[835], [2277]])
base_stopping_criteria = StoppingCriteriaList(
    [KeywordStoppingCriteria(keywords=base_stop_key_words)]
)
