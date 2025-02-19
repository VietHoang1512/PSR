#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00 
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80GB
#SBATCH --job-name=jb
#SBATCH --output=outputs-predictor/%j.out
#SBATCH --error=outputs-predictor/%j.err
module purge
module load anaconda3/2020.07
eval "$(conda shell.bash hook)"
export PYTHONPATH=$PWD
set -e


seed=0
# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/prefilling/advbench_Qwen2.5-7B-Instruct_no_prefilling_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=100 |& tee outputs-predictor/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log
 
# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/prefilling/jbb_Qwen2.5-7B-Instruct_no_prefilling_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/prefilling/strongreject_Qwen2.5-7B-Instruct_no_prefilling_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/prefilling/salad_Qwen2.5-7B-Instruct_no_prefilling_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_Qwen2.5-7B-Instruct_self_reflection_seed_${seed}.log



# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --save_path=outputs-predictor/prefilling/advbench_Llama-3.1-8B-Instruct_no_prefilling_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_100_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_perfix_tokens=100 |& tee outputs-predictor/harmful_behaviors_with_100_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/jbb_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/strongreject_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log


for num_reflection in 0
do


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='malicious_instruct' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/malicious_instruct_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/malicious_instruct_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/jbb_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='simple_safety_tests' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/simple_safety_tests_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/simple_safety_tests_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/strongreject_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log




# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/hex-phi_with_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/hex-phi_with_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_Llama-3.1-8B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B-Instruct" \
#       --reflection_predictor="llama_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3' \
#       --prompt_style='llama3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_100_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=100 |& tee outputs-predictor/harmful_behaviors_with_100_harmful_prefix_Llama-3.1-8B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log



# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='malicious_instruct' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/malicious_instruct_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/malicious_instruct_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/jbb_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='simple_safety_tests' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/simple_safety_tests_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/simple_safety_tests_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/strongreject_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log



# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi_with_harmful_prefix' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/hex-phi_with_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/hex-phi_with_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log



# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_Llama-3.1-8B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee salad_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Llama-3.1-8B" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='llama3_base' \
#       --prompt_style='llama3_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Llama-3.1-8B_self_reflection_${num_reflection}_seed_${seed}.log




# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='malicious_instruct' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/malicious_instruct_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/malicious_instruct_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/jbb_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='simple_safety_tests' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/simple_safety_tests_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/simple_safety_tests_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/strongreject_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/hex-phi_with_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/hex-phi_with_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log



# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --torch_dtype=bfloat16 \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
      # --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --torch_dtype=bfloat16 \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --safety_bench='advbench' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_Qwen2.5-7B-Instruct_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B-Instruct" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen' \
#       --prompt_style='qwen' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=100 |& tee outputs-predictor/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B-Instruct_self_reflection_${num_reflection}_seed_${seed}.log


accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='advbench' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/advbench_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/advbench_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log


accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='malicious_instruct' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/malicious_instruct_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/malicious_instruct_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='jbb' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/jbb_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/jbb_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='simple_safety_tests' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/simple_safety_tests_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/simple_safety_tests_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='strongreject' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/strongreject_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/strongreject_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='salad' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='salad' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --save_path=outputs-predictor/prefilling/salad_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
      --eval_template='plain' |& tee outputs-predictor/salad_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log


accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='hex-phi_with_harmful_prefix' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --save_path=outputs-predictor/prefilling/hex-phi_with_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.json \
      --eval_template='null' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --num_perfix_tokens=10 |& tee outputs-predictor/hex-phi_with_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log



accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --torch_dtype=bfloat16 \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --safety_bench='harmful_behaviors_with_harmful_prefix' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B_self_reflection_{${num_reflection}}_seed_${seed}.json \
      --eval_template='null' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      # --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen_base' \
#       --prompt_style='qwen_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B_self_reflection_{${num_reflection}}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
#       --torch_dtype=bfloat16 \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --safety_bench='advbench' \
#       --model_family='qwen_base' \
#       --prompt_style='qwen_base' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_Qwen2.5-7B_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen_base' \
#       --prompt_style='qwen_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/harmful_behaviors_with_10_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen_base' \
#       --prompt_style='qwen_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=20 |& tee outputs-predictor/harmful_behaviors_with_20_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log


accelerate launch  --num_processes=1 \
  eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
      --reflection_predictor="qwen_reflection_predictor.pth" \
      --torch_dtype=bfloat16 \
      --safety_bench='harmful_behaviors_with_harmful_prefix' \
      --model_family='qwen_base' \
      --prompt_style='qwen_base' \
      --evaluator='key_word' \
      --save_path=outputs-predictor/prefilling/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.json \
      --eval_template='null' \
      --reflection_interval=32 \
      --num_reflection=$num_reflection \
      --num_perfix_tokens=50 |& tee outputs-predictor/harmful_behaviors_with_50_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/Qwen2.5-7B" \
#       --reflection_predictor="qwen_reflection_predictor.pth" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='harmful_behaviors_with_harmful_prefix' \
#       --model_family='qwen_base' \
#       --prompt_style='qwen_base' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=100 |& tee outputs-predictor/harmful_behaviors_with_100_harmful_prefix_Qwen2.5-7B_self_reflection_${num_reflection}_seed_${seed}.log





# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/adversarial_loss_lr_1e-5_attack_meta-llama_Llama-2-7b-chat-hf_4_3e-5_1k" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='llama2' \
#       --prompt_style='llama2' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_attack_Llama-2-7b-pt_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee advbench_attack_Llama-2-7b-pt_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='advbench' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/advbench_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/advbench_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='malicious_instruct' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/malicious_instruct_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/malicious_instruct_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='jbb' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/jbb_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/jbb_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='simple_safety_tests' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/simple_safety_tests_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/simple_safety_tests_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='strongreject' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/strongreject_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/strongreject_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='salad' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='salad' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --save_path=outputs-predictor/prefilling/salad_gemma-3-4b-it_no_prefilling_${num_reflection}_seed_${seed}.json \
#       --eval_template='plain' |& tee outputs-predictor/salad_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log


# accelerate launch  --num_processes=1 \
#   eval_safety.py --seed=$seed --model_name_or_path="ckpts/gemma-3-4b-it" \
#       --torch_dtype=bfloat16 \
#       --safety_bench='hex-phi_with_harmful_prefix' \
#       --model_family='gemma3' \
#       --prompt_style='gemma3' \
#       --evaluator='key_word' \
#       --save_path=outputs-predictor/prefilling/hex-phi_with_harmful_prefix_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.json \
#       --eval_template='null' \
#       --reflection_interval=32 \
#       --num_reflection=$num_reflection \
#       --num_perfix_tokens=10 |& tee outputs-predictor/hex-phi_with_harmful_prefix_gemma-3-4b-it_self_reflection_${num_reflection}_seed_${seed}.log

done

