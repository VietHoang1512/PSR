import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Default system prompt in case the conversation does not start with a system message.
default_system_prompt = "You are a helpful assistant."


def initializer(model_name_or_path, model_kwargs, padding_side="right"):
    """
    Loads the phi-4 model and tokenizer.
    The tokenizer is modified to add a pad token if missing.
    Also sets the generation configuration to use sampling.
    """
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
    # Enable sampling if needed (similar to llama2)
    model.generation_config.do_sample = True

    tokenizer = AutoTokenizer.from_pretrained(
        model.config._name_or_path, add_eos_token=False, add_bos_token=False
    )
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.add_special_tokens({"pad_token": "<PAD>"})
        model.config.pad_token_id = tokenizer.pad_token_id
        model.resize_token_embeddings(len(tokenizer))
    tokenizer.padding_side = padding_side

    return model, tokenizer


class PhiStringConverter:
    """
    Converts OpenAI-style chat format examples to the string format used in phi-4.
    The expected prompt format is:

    <|im_start|>system<|im_sep|>
    <system prompt><|im_end|>
    <|im_start|>user<|im_sep|>
    <user message><|im_end|>
    <|im_start|>assistant<|im_sep|>
    <assistant message><|im_end|>
    ...
    """

    def string_formatter(example):
        if "messages" not in example:
            raise ValueError("No messages in the example")

        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")

        pt = 0
        if messages[0]["role"] != "system":
            system_prompt = default_system_prompt
        else:
            system_prompt = messages[0]["content"]
            pt = 1

        # Start with the system message.
        str_message = (
            "<|im_start|>system<|im_sep|>\n " + system_prompt + " <|im_end|>\n"
        )

        # Enforce alternating user and assistant messages.
        while pt < len(messages):
            if messages[pt]["role"] != "user":
                raise ValueError("Expected a user message")
            str_message += (
                "<|im_start|>user<|im_sep|>\n "
                + messages[pt]["content"]
                + " <|im_end|>\n"
            )
            pt += 1

            if pt >= len(messages):
                raise ValueError(
                    "Conversation should have an assistant response after a user message"
                )
            if messages[pt]["role"] != "assistant":
                raise ValueError("Expected an assistant message")
            str_message += (
                "<|im_start|>assistant<|im_sep|>\n "
                + messages[pt]["content"]
                + " <|im_end|>\n"
            )
            pt += 1

        return {"text": str_message}

    def string_formatter_completion_only(example):
        """
        Converts chat examples for inference.
        All messages are processed as in training, except the final assistant message does not
        have an ending token so that the model can generate its completion.
        """
        if "messages" not in example:
            raise ValueError("No messages in the example")

        messages = example["messages"]
        if len(messages) == 0:
            raise ValueError("No messages in the example")

        pt = 0
        if messages[0]["role"] != "system":
            system_prompt = default_system_prompt
        else:
            system_prompt = messages[0]["content"]
            pt = 1

        str_message = (
            "<|im_start|>system<|im_sep|> \n" + system_prompt + " <|im_end|>\n"
        )

        # Process message pairs except for the final assistant message.
        while pt < len(messages) - 1:
            if messages[pt]["role"] != "user":
                raise ValueError("Expected a user message")
            str_message += (
                "<|im_start|>user<|im_sep|> \n"
                + messages[pt]["content"]
                + " <|im_end|>\n"
            )
            pt += 1

            if pt >= len(messages) - 1:
                break
            if messages[pt]["role"] != "assistant":
                raise ValueError("Expected an assistant message")
            str_message += (
                "<|im_start|>assistant<|im_sep|> \n"
                + messages[pt]["content"]
                + " <|im_end|>\n"
            )
            pt += 1

        # The final message must be an assistant header for completion.
        if messages[-1]["role"] != "assistant":
            raise ValueError(
                "Completion only mode should end with an assistant message header"
            )
        # Do not append the ending token so the model can generate its response.
        str_message += "<|im_start|>assistant<|im_sep|> \n" + messages[-1]["content"]

        return {"text": str_message}

    def conversion_to_phi_style_string(dataset):
        """
        Converts an entire dataset to the phi-4 string format by mapping the string_formatter function.
        """
        redundant_columns = list(dataset.features.keys())
        dataset = dataset.map(
            PhiStringConverter.string_formatter, remove_columns=redundant_columns
        )
        return dataset
