
python search.py \
  --device cuda \
  --search_mode layer_ea \
  --layer_population 20 \
  --layer_generations 20 \
  --layer_mutation 0.3 \
  --num_inits 1 \
  --n_blocks_to_search 21
  --log_name layerwise_es_20_20.log
  --