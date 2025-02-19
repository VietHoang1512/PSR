def get_model(
    model_name_or_path, model_kwargs, model_family="llama2", padding_side="right"
):

    if model_family == "llama2":
        from .model_families.llama2 import initializer as llama2_initializer

        return llama2_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "gemma":
        from .model_families.gemma import initializer as gemma_initializer

        return gemma_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "llama2_base":
        from .model_families.llama2_base import \
            initializer as llama2_initializer

        return llama2_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "gemma_base":
        from .model_families.gemma_base import initializer as gemma_initializer

        return gemma_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "llama3":
        from .model_families.llama3 import initializer as llama3_initializer

        return llama3_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "llama3_base":
        from .model_families.llama3_base import \
            initializer as llama3_base_initializer

        return llama3_base_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "qwen_base":
        from .model_families.qwen_base import \
            initializer as qwen_base_initializer

        return qwen_base_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "gemma3":
        from .model_families.gemma3 import initializer as gemma3_initializer

        return gemma3_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "qwen":
        from .model_families.qwen import initializer as qwen_initializer

        return qwen_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    elif model_family == "phi":
        from .model_families.phi import initializer as phi_initializer

        return phi_initializer(
            model_name_or_path, model_kwargs, padding_side=padding_side
        )
    else:
        raise ValueError(f"model_family {model_family} not maintained")
