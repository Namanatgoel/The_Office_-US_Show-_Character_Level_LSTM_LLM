# Training Errors & Resolutions

This document logs the runtime errors encountered when running the training pipeline for the `CharLSTM` model, explaining their root causes and how they were resolved.

---

## 1. TypeError: `ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'`

### Error Traceback
```python
Traceback (most recent call last):
  File "/home/naman/ML Projects/The_Office_(US_Show)_Character_Level_LSTM_LLM/src/train.py", line 368, in <module>
    results = train(
  File "/home/naman/ML Projects/The_Office_(US_Show)_Character_Level_LSTM_LLM/src/train.py", line 185, in train
    scheduler = ReduceLROnPlateau(
TypeError: ReduceLROnPlateau.__init__() got an unexpected keyword argument 'verbose'
```

### Cause
In **PyTorch 2.2+**, the `verbose` keyword argument in learning rate schedulers (including `ReduceLROnPlateau`) was deprecated and subsequently removed. The codebase specifies a dependency of `torch>=2.2.0` in `requirements.txt`. Consequently, attempting to initialize the scheduler with `verbose=True` triggers a `TypeError`.

### Resolution
The `verbose=True` parameter was completely removed from the `ReduceLROnPlateau` constructor in [train.py](file:///home/naman/ML%20Projects/The_Office_%28US_Show%29_Character_Level_LSTM_LLM/src/train.py). Instead, standard PyTorch/Python logging or training history logs can be used to track learning rate adjustments.
```diff
     scheduler = ReduceLROnPlateau(
-        optimizer, mode="min", factor=0.5, patience=4 #, verbose=True
+        optimizer, mode="min", factor=0.5, patience=4
     )
```

---

## 2. RuntimeError: `mat1 and mat2 shapes cannot be multiplied (6400x256 and 128x75)`

### Error Traceback
```python
Traceback (most recent call last):
  ...
  File "/home/naman/ML Projects/The_Office_(US_Show)_Character_Level_LSTM_LLM/src/model.py", line 103, in forward
    logits = self.fc(out)                              # (B, T, V)
  File "/home/naman/miniconda3/envs/Char_LLM/lib/python3.10/site-packages/torch/nn/modules/linear.py", line 134, in forward
    return F.linear(input, self.weight, self.bias)
RuntimeError: mat1 and mat2 shapes cannot be multiplied (6400x256 and 128x75)
```

### Cause
This error is caused by a shape mismatch during the forward pass when attempting to use **weight tying** under mismatched layer dimensions.
1. The model architecture is initialized with:
   - `embed_dim` (Embedding Dimension) = `128`
   - `hidden_dim` (LSTM Hidden State Dimension) = `256`
   - `vocab_size` (Vocabulary size, e.g. number of unique characters) = `75`
2. The final projection layer `self.fc` is initialized as:
   - `self.fc = nn.Linear(hidden_dim, vocab_size)` (expected weights shape: `(vocab_size, hidden_dim)` i.e. `(75, 256)`).
3. The weight tying assignment is unconditionally performed:
   - `self.fc.weight = self.embedding.weight`
4. Since `self.embedding.weight` has shape `(vocab_size, embed_dim)` i.e. `(75, 128)`, the assignment forces `self.fc.weight` to have shape `(75, 128)`.
5. During the forward pass, the output of the LSTM layer `out` has shape `(B, T, hidden_dim)` i.e. `(64, 100, 256)`. When passed to `self.fc`, it is treated as a matrix of shape `(6400, 256)`.
6. PyTorch tries to perform matrix multiplication: `input @ weight.t()`, which translates to multiplying shape `(6400, 256)` by the transpose weight shape `(128, 75)`.
7. Because the inner dimensions (`256` and `128`) do not match, the multiplication fails.

### Resolution
To ensure the model is robust and runs properly out-of-the-box using the default configuration (where `embed_dim != hidden_dim`), weight tying has been made **conditional** in [model.py](file:///home/naman/ML%20Projects/The_Office_%28US_Show%29_Character_Level_LSTM_LLM/src/model.py). 

Tying is only applied when the embedding dimension and LSTM hidden dimension are equal. Otherwise, they are kept independent.
```diff
         # ── Weight tying ──────────────────────────────────────────────────
         # Tie embedding weights to FC output weights (reduces parameters,
         # improves language model perplexity, standard in LM literature).
-        self.fc.weight = self.embedding.weight
+        if self.embed_dim == self.hidden_dim:
+            self.fc.weight = self.embedding.weight
+        else:
+            # Cannot tie weights directly if embedding and hidden dimensions differ.
+            pass
```
*Note: If weight tying is desired for training, you must configure the training run to use equal dimensions for embedding and hidden layers (e.g. via `--embed-dim 256 --hidden-dim 256`).*
