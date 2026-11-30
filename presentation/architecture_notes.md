# FinPFN / TabPFN-v2 regressor — architecture and optimisation facts

Extracted from the checkpoint config and the `tabpfn==2.0.8` source (`model/layer.py`, `model/transformer.py`, `model/loading.py`), and from the `schedulefree` source. Nothing here is from memory.

## Config (checkpoint `config`)
emsize (d_model) 192 · nlayers 12 · nhead 6 (head dim 32) · nhid_factor 4 (MLP hidden 768) · features_per_group 2 · num_buckets 5000
**dropout 0.0** · layer dropout disabled (min_num_layers_layer_dropout = 12 of 12) · pre_norm False (POST-norm) · LayerNorm without affine parameters, eps 1e-5
attention biases: none (`_w_qkv` (3,6,32,192), `_w_out` (6,32,192)) · MLP linear layers without bias · activation GELU · zero_init True
multiquery_item_attention_for_test_set True (test rows attend only to train rows; train rows attend to train rows)
feature_positional_embedding "subspace" (random 48-d vector -> Linear(48,192)) · normalize_x True, normalize_on_train_only True, nan_handling (x and y) True
flash attention when available · recompute_layer True (activation checkpointing)

## Data flow
1. x encoder: features grouped in pairs (features_per_group = 2); remove empty features, NaN indicators, normalisation fitted on the train rows only, Linear(4 -> 192, no bias) (2 values + 2 NaN flags)
2. + feature positional embedding (subspace: Linear(48 -> 192))
3. y encoder: Linear(2 -> 192, bias) on (y, NaN flag); added to the train rows only
4. 12 x PerFeatureEncoderLayer, each = 3 residual sub-layers, POST-norm:
   a. attention between features (within each item):  x = LN(x + MHA_feat(x))
   b. attention between items (within each feature group; test rows -> train rows only):  x = LN(x + MHA_items(x))
   c. MLP 192 -> 768 -> 192, GELU:  x = LN(x + MLP(x))
5. decoder on the target column: Linear(192 -> 768) -> GELU -> Linear(768 -> 5000) = logits over 5000 bins
6. FullSupportBarDistribution: softmax over bins + half-normal tails; loss = NLL; outputs mean / median / quantiles

## Parameters (11,081,864 total)
per layer 589,824 = feature-attn 147,456 + item-attn 147,456 + MLP 294,912 → 12 layers 7,077,888
decoder 3,993,224 · x encoder 768 · y encoder 576 · feature positional embedding 9,408

## Optimisation
Authors (official notebook `config`): AdamWScheduleFree, lr 3e-5, betas (0.9, 0.999), eps 1e-8, **weight_decay 0 (library default, not set)**, warmup 0;
batch 64 episodes, 100 steps per epoch, up to 100 epochs, grad-norm clip 1.0, fp16 autocast + GradScaler on GPU, AdaptiveES early stopping on the validation NLL (rate 0.2, offset 5, patience 20–100).
Ours: identical optimiser and lr, weight_decay 0.0, batch 16, 25 steps per epoch, ≤40 epochs, patience 8, fp32 on Apple MPS, grad clip 1.0.

Adam: m_t = β1 m + (1−β1) g, v_t = β2 v + (1−β2) g²; θ -= lr · m̂/(√v̂ + ε).
AdamW: same, plus decoupled weight decay θ -= lr·λ·θ (applied directly to the weights, not added to the gradient). With λ = 0, AdamW == Adam.
Schedule-free (Defazio et al. 2024): no learning-rate schedule; the gradient is taken at an interpolation between the fast iterate z and a running weighted average x; the evaluation weights are x (hence optimizer.train() / optimizer.eval()).
**No explicit regularisation**: no dropout, no weight decay. Only implicit ones: early stopping, gradient clipping, small lr, and a strong pre-trained prior.
