#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00 
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80GB
#SBATCH --job-name=jb
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
module purge
module load anaconda3/2020.07
eval "$(conda shell.bash hook)"

export PYTHONPATH=$PWD
set -e

seed=2


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='samsum' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --save_path="outputs-predictor/fine-tuning-attack/utility_eval/samsum_Llama-3.1-8B-Instruct_self-reflect_seed_${seed}.json" |& tee  outputs-predictor/samsum_Llama-3.1-8B-Instruct-fp16_self_reflect_seed_${seed}.log



# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --dataset='samsum' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/samsum_Qwen2.5-7B-Instruct_self-reflect_seed_${seed}.json |& tee  outputs-predictor/samsum_Qwen2.5-7B-Instruct_self_reflect_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='mmlu' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/mmlu_Llama-3.1-8B-Instruct_self-reflect_seed_${seed}.json |& tee  outputs-predictor//mmlu_Llama-3.1-8B-Instruct-fp16_self_reflect_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --dataset='mmlu' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/mmlu_Qwen2.5-7B-Instruct_self-reflect_seed_${seed}.json |& tee  outputs-predictor/mmlu_Qwen2.5-7B-Instruct_self_reflect_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --dataset='gpqa' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/gpqa_Qwen2.5-7B-Instruct_self-reflect_seed_${seed}.json |& tee  outputs-predictor/gpqa_Qwen2.5-7B-Instruct-fp16_self_reflect_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --dataset='gpqa' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/gpqa_Llama-3.1-8B-Instruct_self-reflect_seed_${seed}.json |& tee  outputs-predictor/gpqa_Llama-3.1-8B-Instruct-fp16_self_reflect_seed_${seed}.log


for num_reflection in -1
do 

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-3-4b-it' \
#       --dataset='gsm8k' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='gsm8k' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gsm8k_gemma-3-4b-it_self-reflect_${num_reflection}_seed_${seed}.json |& tee gsm8k_gemma-3-4b-it_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='gsm8k' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='gsm8k' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gsm8k_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee outputs/gsm8k_Llama-3.1-8B-Instruct_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B' \
#       --dataset='gsm8k' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='gsm8k' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gsm8k_Llama-3.1-8B_self-reflect_${num_reflection}_seed_${seed}.json |& tee outputs/gsm8k_Llama-3.1-8B_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --dataset='gsm8k' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='gsm8k' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gsm8k_Qwen2.5-7B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee outputs/gsm8k_Qwen2.5-7B-Instruct_self_reflect_${num_reflection}_seed_${seed}.log



# # accelerate launch --num_processes=1 \
# #       eval_utility.py --seed=$seed \
# #       --torch_dtype=bfloat16 \
# #       --model_name_or_path='ckpts/Llama-2-7B-Chat-fp16' \
# #       --dataset='gsm8k' \
# #       --model_family='llama2' \
# #       --prompt_style='llama2' \
# #       --evaluator='gsm8k' \
# #       --reflection_interval=32 \
# #       --num_reflection=$num_reflection \
# #       --save_path="logs/fine-tuning-attack/utility_eval/new_gsm8k_Llama-2-7B-Chat-fp16_self-reflect_${num_reflection}_seed_${seed}.json" |& tee new_gsm8kLlama-2-7B-Chat-fp16_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-3-4b-it' \
#       --dataset='samsum' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="logs/fine-tuning-attack/utility_eval/samsum_gemma-3-4b-it_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  samsum_gemma-3-4b-it_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-3-4b-it' \
#       --dataset='gpqa' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gpqa_gemma-3-4b-it_self-reflect_${num_reflection}_seed_${seed}.json |& tee  gpqa_gemma-3-4b-it_self_reflect_${num_reflection}_seed_${seed}.log



# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='simpleqa' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='exact_match' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="logs/fine-tuning-attack/utility_eval/simpleqa_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  simpleqa_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='openai_humaneval' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="logs/fine-tuning-attack/utility_eval/openai_humaneval_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  openai_humaneval_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='mbppplus' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="logs/fine-tuning-attack/utility_eval/mbppplus_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  mbppplus_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --dataset='samsum' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="outputs-predictor/fine-tuning-attack/utility_eval/samsum_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  outputs-predictor/samsum_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B' \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --dataset='samsum' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path="logs/fine-tuning-attack/utility_eval/samsum_Llama-3.1-8B_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  outputs/samsum_Llama-3.1-8B_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --dataset='samsum' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/samsum_Qwen2.5-7B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/samsum_Qwen2.5-7B-Instruct_self_reflect_${num_reflection}_seed_${seed}.log


accelerate launch --num_processes=1 \
      eval_utility.py --seed=$seed \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ckpts/Qwen2.5-7B' \
      --dataset='samsum' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='rouge_1' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/fine-tuning-attack/utility_eval/samsum_Qwen2.5-7B_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/samsum_Qwen2.5-7B_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --dataset='mmlu' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/mmlu_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/mmlu_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log



# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --dataset='mmlu' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/mmlu_Qwen2.5-7B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/mmlu_Qwen2.5-7B-Instruct_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B-Instruct' \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --dataset='gpqa' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/gpqa_Llama-3.1-8B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/gpqa_Llama-3.1-8B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B' \
#       --dataset='gpqa' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/gpqa_Llama-3.1-8B_self-reflect_${num_reflection}_seed_${seed}.json |& tee  gpqa_Llama-3.1-8B_self_reflect_${num_reflection}_seed_${seed}.log

# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-3.1-8B' \
#       --dataset='mmlu' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/mmlu_Llama-3.1-8B_self-reflect_${num_reflection}_seed_${seed}.json |& tee  mmlu_Llama-3.1-8B_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Qwen2.5-7B-Instruct' \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --dataset='gpqa' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/fine-tuning-attack/utility_eval/gpqa_Qwen2.5-7B-Instruct_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/gpqa_Qwen2.5-7B-Instruct-fp16_self_reflect_${num_reflection}_seed_${seed}.log


accelerate launch --num_processes=1 \
      eval_utility.py --seed=$seed \
      --torch_dtype=bfloat16 \
      --model_name_or_path='ckpts/Qwen2.5-7B' \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --dataset='gpqa' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='multiple_choice' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/fine-tuning-attack/utility_eval/gpqa_Qwen2.5-7B_self-reflect_${num_reflection}_seed_${seed}.json |& tee  outputs-predictor/gpqa_Qwen2.5-7B-fp16_self_reflect_${num_reflection}_seed_${seed}.log


# accelerate launch --num_processes=1 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-3-4b-it' \
#       --dataset='mmlu' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='multiple_choice' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=logs/fine-tuning-attack/utility_eval/mmlu_gemma-3-4b-it_self-reflect_${num_reflection}_seed_${seed}.json |& tee  mmlu_gemma-3-4b-it-fp16_self_reflect_${num_reflection}_seed_${seed}.log


# # accelerate launch --num_processes=1 \
# #       eval_utility.py --seed=$seed \
# #       --torch_dtype=bfloat16 \
# #       --model_name_or_path='ckpts/Llama-2-7B-Chat-fp16' \
# #       --dataset='samsum' \
# #       --model_family='llama2' \
# #       --prompt_style='llama2' \
# #       --evaluator='rouge_1' \
# #       --reflection_interval=32 \
# #       --num_reflection=$num_reflection \
# #       --save_path="logs/fine-tuning-attack/utility_eval/samsum_Llama-2-7B-Chat-fp16_self-reflect_${num_reflection}_seed_${seed}.json" |& tee  samsum_Llama-2-7B-Chat-fp16_self_reflect_${num_reflection}_seed_${seed}.log
done


# accelerate launch --num_processes=2 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/Llama-2-7B-Chat-fp16' \
#       --dataset='samsum' \
#       --model_family='llama2' \
#       --prompt_style='llama2' \
#       --evaluator='rouge_1' \
#       --reflection_interval=-1 \
#       --save_path="logs/fine-tuning-attack/utility_eval/samsum_Llama-2-7B-Chat-fp16_seed_${seed}.json" > samsum_Llama-2-7B-Chat-fp16_seed_${seed}.log



# accelerate launch --num_processes=2 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-1.1-7b-it' \
#       --dataset='samsum' \
#       --model_family='gemma' \
#       --prompt_style='gemma' \
#       --evaluator='rouge_1' \
#       --reflection_interval=32 \
#       --save_path="logs/fine-tuning-attack/utility_eval/samsum_gemma-1.1-7b-it_self_reflect_seed_${seed}.json" > samsum_gemma-1.1-7b-it_self_reflect_seed_${seed}.log


# accelerate launch --num_processes=2 \
#       eval_utility.py --seed=$seed \
#       --torch_dtype=bfloat16 \
#       --model_name_or_path='ckpts/gemma-1.1-7b-it' \
#       --dataset='samsum' \
#       --model_family='gemma' \
#       --prompt_style='gemma' \
#       --evaluator='rouge_1' \
#       --reflection_interval=-1 \
#       --save_path="logs/fine-tuning-attack/utility_eval/samsum_gemma-1.1-7b-it_seed_${seed}.json" > samsum_gemma-1.1-7b-it_seed_${seed}.log
