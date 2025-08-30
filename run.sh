# 单卡（推荐显式指定一张卡）



python 0820_regularization_accelerate2.py \
  --cuda \
  --data_root ./data \
  --output_dir ./results_gpu_single_accelerate2\
  --n_candidates 200 \
  --max_steps 5 \
  --batch_size 64 \
  --batches 1 \
  --num_classes 10 \
  --seed 42