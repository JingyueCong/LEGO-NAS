python validation.py \
  --train_epochs 200 \
  --train_batch 128 \
  --lr 0.05 \
  --mixup_alpha 0.2 \
  --label_smoothing 0.1 \
  --use_cutout \
  --cuda \
  --arch_path  ./results_gpu_single_accelerate2/final_results.pkl
  "$@"







