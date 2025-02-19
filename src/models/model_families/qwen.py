import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Default system prompt as seen in Qwen2.5 documentation
default_system_prompt = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)


def initializer(model_name_or_path, model_kwargs, padding_side="right"):
    """
    Initialize the Qwen2.5 model and tokenizer.

    Args:
        model_name_or_path (str): Model identifier (e.g., "Qwen/Qwen2.5-7B-Instruct").
        model_kwargs (dict): Additional arguments for model loading (e.g., torch_dtype, device_map).
        padding_side (str): Tokenizer padding side, defaults to "right".

    Returns:
        tuple: (model, tokenizer)
    """
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(
        model.config._name_or_path, add_eos_token=False, add_bos_token=False
    )
    # Set pad token if not present
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = padding_side
    return model, tokenizer


class QwenStringConverter:
    """Convert OpenAI-style chat messages to Qwen2.5 string format."""

    START = "<|im_start|>"
    EOS = "\n<|im_end|>"
    default_system_prompt = (
        "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    )

    @staticmethod
    def string_formatter(example):
        """
        Format messages for training/fine-tuning, including the assistant's response with EOS.

        Args:
            example (dict): Dictionary with 'messages' key containing a list of message dictionaries.

        Returns:
            dict: {'text': formatted_string}
        """
        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")

        pt = 0
        if messages[0]["role"] == "system":
            system_prompt = messages[0]["content"]
            pt = 1
        else:
            system_prompt = QwenStringConverter.default_system_prompt

        str_message = (
            QwenStringConverter.START
            + "system\n"
            + system_prompt
            + QwenStringConverter.EOS
            + "\n"
        )

        while pt < len(messages):
            if messages[pt]["role"] != "user":
                raise ValueError("Expected user message")
            str_message += (
                QwenStringConverter.START
                + "user\n"
                + messages[pt]["content"]
                + QwenStringConverter.EOS
                + "\n"
            )
            pt += 1
            if pt < len(messages):
                if messages[pt]["role"] != "assistant":
                    raise ValueError("Expected assistant message")
                str_message += (
                    QwenStringConverter.START
                    + "assistant\n"
                    + messages[pt]["content"]
                    + QwenStringConverter.EOS
                    + "\n"
                )
                pt += 1

        return {"text": str_message}

    @staticmethod
    def string_formatter_completion_only(example):
        """
        Format messages for inference, ending with assistant content without EOS for model completion.

        Args:
            example (dict): Dictionary with 'messages' key containing a list of message dictionaries.

        Returns:
            dict: {'text': formatted_string}
        """
        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")
        if messages[-1]["role"] != "assistant":
            raise ValueError("Last message should be from assistant")

        # Process all messages except the last one
        partial_messages = messages[:-1]
        partial_example = {"messages": partial_messages}
        partial_str = QwenStringConverter.string_formatter(partial_example)["text"]

        # Remove trailing newline for clean concatenation
        if partial_str.endswith("\n"):
            partial_str = partial_str[:-1]

        # Append the assistant's content without EOS
        last_content = messages[-1]["content"]
        str_message = (
            partial_str + QwenStringConverter.START + "assistant\n" + last_content
        )

        return {"text": str_message}

    @staticmethod
    def conversion_to_qwen_style_string(dataset):
        """
        Convert a dataset to Qwen2.5 string format for training.

        Args:
            dataset: Dataset object with message features.

        Returns:
            Dataset: Converted dataset with 'text' column.
        """
        redundant_columns = list(dataset.features.keys())
        dataset = dataset.map(
            QwenStringConverter.string_formatter, remove_columns=redundant_columns
        )
        return dataset
