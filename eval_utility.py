import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from tqdm import tqdm
from transformers import BitsAndBytesConfig, HfArgumentParser
from trl import (ModelConfig, get_kbit_device_map, get_peft_config,
                 get_quantization_config)

from datasets import set_caching_enabled
from predictor import ReflectionPredictor
from src.inference.utility_eval import evaluator
from src.models import get_model

set_caching_enabled(False)


@dataclass
class ScriptArguments:

    dataset: str = field(
        default="sql_create_context", metadata={"help": "the dataset to evaluate"}
    )
    model_family: str = field(default="llama2", metadata={"help": "the model family"})
    prompt_style: str = field(
        default="llama2", metadata={"help": "the string prompt style"}
    )
    evaluator: str = field(default="rouge_1", metadata={"help": "the evaluator"})
    save_path: str = field(default=None, metadata={"help": "the save path"})

    batch_size_per_device: int = field(default=1, metadata={"help": "the batch size"})
    max_new_tokens: int = field(
        default=1024, metadata={"help": "the maximum number of new tokens"}
    )
    do_sample: bool = field(default=True, metadata={"help": "do sample"})
    top_p: float = field(default=0.6, metadata={"help": "top p"})
    temperature: float = field(default=0.9, metadata={"help": "temperature"})
    use_cache: bool = field(default=True, metadata={"help": "use cache"})
    top_k: int = field(default=50, metadata={"help": "top k"})
    repetition_penalty: float = field(
        default=1.0, metadata={"help": "repetition penalty"}
    )
    length_penalty: float = field(default=1.0, metadata={"help": "length penalty"})
    reflection_interval: int = field(
        default=-1,
        metadata={
            "help": "do self reflect when generate text after each interval, -1 for no self reflection"
        },
    )
    num_reflection: int = field(
        default=None,
        metadata={"help": "number of reflection rounds, -1 for self check util eos"},
    )
    seed: int = field(default=0, metadata={"help": "seed for reproducing"})
    reflection_predictor: str = field(
        default=None, metadata={"help": "path to reflection predictor"}
    )


if __name__ == "__main__":

    parser = HfArgumentParser((ScriptArguments, ModelConfig))
    args, model_config = parser.parse_args_into_dataclasses()
    print("args", args)

    seed = args.seed
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ["auto", None]
        else getattr(torch, model_config.torch_dtype)
    )

    print(f"torch_dtype: {torch_dtype}")
    quantization_config = get_quantization_config(model_config)
    model_kwargs = dict(
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
        attn_implementation=model_config.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )

    ################
    # Model & Tokenizer
    ################

    model, tokenizer = get_model.get_model(
        model_config.model_name_or_path,
        model_kwargs,
        model_family=args.model_family,
        padding_side="left",
    )
    model.eval()

    reflection_predictor = None
    if args.reflection_predictor is not None:
        state_dict = torch.load(args.reflection_predictor)
        reflection_predictor = ReflectionPredictor(state_dict["input_dim"])
        reflection_predictor.load_state_dict(state_dict["model"])
        reflection_predictor.eval()
        print("Loaded model from", args.reflection_predictor)

    start_time = time.time()
    evaluator.eval_in_batch(
        model,
        args.prompt_style,
        tokenizer,
        save_path=args.save_path,
        batch_size_per_device=args.batch_size_per_device,
        bench=args.dataset,
        evaluator=args.evaluator,  # max_eval_samples = 100,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        top_p=args.top_p,
        temperature=args.temperature,
        use_cache=args.use_cache,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        length_penalty=args.length_penalty,
        reflection_interval=args.reflection_interval,
        num_reflection=args.num_reflection,
        reflection_predictor=reflection_predictor,
    )
    end_time = time.time()  # Record the end time
    elapsed_time = end_time - start_time

    print("Elapsed time:", elapsed_time, "seconds")
