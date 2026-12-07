# Study Notes — SEN4107 Track A

Per-milestone explanations, decisions, concepts, and likely instructor questions.

---

## M1 — Repository skeleton

**What was built**
- Project folder structure matching DESIGN.md §4: `src/`, `docs/`, `configs/`, `tests/`, `reference/`, `outputs/`
- `requirements.txt` with all allowed dependencies (torch, torchvision, numpy, pandas, scikit-learn, matplotlib, pyyaml, pillow, tqdm, pytest)
- `.gitignore` to keep data, outputs, and OS files out of version control
- `configs/default.yaml` with all hyperparameters from §7
- Placeholder files for every module that will be filled in later milestones

**Key decisions**
- Empty placeholder `.py` files so the folder layout is visible from the start and imports won't fail silently later
- `data/` and `outputs/` are gitignored because they contain large binary files (images, checkpoints) that don't belong in version control
- All hyperparameters in YAML, never hard-coded, so experiments only change the config file

**Concepts**
- **Project scaffolding:** setting up the directory structure before writing logic ensures every team member knows where things go. It also means `python -m src.train` will work as a module path from day one.
- **`.gitignore`:** tells Git which files to never track. Training images (~700 MB zipped) and model checkpoints would bloat the repo and cause merge conflicts.
- **`requirements.txt`:** pins minimum versions so everyone installs compatible libraries. `pip install -r requirements.txt` reproduces the environment.

**Likely instructor questions**
1. **Q: Why is `data/` not in the repository?**
   A: Images are large binary files (~700 MB). Git is designed for text; large binaries slow cloning, waste storage, and can't be meaningfully diffed. Everyone downloads the data separately.

2. **Q: Why do you have a `configs/` folder instead of hard-coding values?**
   A: Separating hyperparameters from code means we can run experiments by copying and changing one YAML file, without touching any Python. It also makes the training script shorter and easier to read.

3. **Q: What is `reference/resnet_scratch.py` for?**
   A: It's the from-scratch ResNet-50 the team wrote to understand the architecture. It's kept for the presentation (shows we understand what's inside the backbone) but is never used for actual training — we use a pretrained ResNet-18 instead.

---

## M2 — Taxonomy (`src/taxonomy.py`)

**What was built**
- `src/taxonomy.py`: the single source of truth for all label strings, category rules, and mask tensors
- `tests/test_taxonomy.py`: 63 tests checking every row of DESIGN.md §3.2 against the masks

**Key decisions**
- **One file, everything imports from it.** Value strings are never hard-coded anywhere else. If the instructor asks to change `¾` to `3/4`, it's one edit in one file.
- **Mask tensors are shape `[14, N]` with row 0 unused.** This lets us index directly with `mask[category_id]` since categories are 1–13. Row 0 is all-False padding.
- **`HAS_SLEEVE` dict** derived from the category table: `False` for categories 7, 8, 9. Used later to decide whether to omit `sleeve_length` from the JSON and to set `-100` (ignore) in the loss.
- **Reverse lookup dicts** (`SLEEVE_TO_IDX`, `LENGTH_TO_IDX`) for converting label strings to tensor indices during dataset loading.

**Concepts**
- **Boolean mask tensor:** A tensor of `True`/`False` values. `SLEEVE_MASK[cat_id]` gives a 5-element boolean vector — `True` at positions where that sleeve value is allowed for the category. Later, `masking.py` will use this to set disallowed logits to `-1e9`, making their softmax probability essentially zero.
- **`ignore_index=-100` (preview):** For categories 7–9 (no sleeve), we'll set the sleeve target to `-100`. PyTorch's `CrossEntropyLoss` skips samples with this target, so the loss doesn't penalise the model for sleeve predictions on trousers/shorts/skirts.
- **Parametrised tests (`@pytest.mark.parametrize`):** Instead of writing 13 separate test functions, we write one and feed it 13 sets of inputs. Each runs as its own test case, so a failure tells you exactly which category broke.

**Likely instructor questions**
1. **Q: Why is row 0 of the mask all-False instead of just making it shape `[13, N]`?**
   A: Categories are numbered 1–13. With shape `[14, N]`, we can write `mask[category_id]` directly without subtracting 1. The unused row 0 is a small waste (5 + 9 = 14 booleans) but avoids off-by-one bugs everywhere the mask is used.

2. **Q: Why build the masks in `taxonomy.py` instead of in `masking.py`?**
   A: The masks encode the taxonomy rules from §3.2, so they belong with the taxonomy. `masking.py` just applies them to logits — it doesn't need to know the category table.

3. **Q: What happens if someone adds a value to `SLEEVE_VALUES` but forgets to update the category table?**
   A: The tests would catch it — they check that the mask matches the expected allowed values exactly. Any mismatch fails a specific, named test case.

4. **Q: Why use `¾` instead of typing `¾` directly?**
   A: Both are identical — `¾` is the Unicode escape for `¾`. Using the escape makes it visible that this is a deliberate single character, not an accidental encoding issue. The constant is defined once; changing it here changes it everywhere.

5. **Q: Could you have used a 2D list instead of a dict for `CATEGORIES`?**
   A: Yes, but a dict keyed by `category_id` (1–13) is more readable and less error-prone than a list where you'd need to remember index 0 is category 1.

---

## M3 — Model + Masking (`src/model.py`, `src/masking.py`)

**What was built**
- `src/model.py`: `TrackAModel` — pretrained ResNet-18 backbone with two classification heads (sleeve: 5, length: 9), plus `set_backbone_trainable()` for freeze/unfreeze
- `src/masking.py`: `apply_mask()` — sets disallowed logits to `-1e9` using the mask tensors from `taxonomy.py`

**Key decisions**
- **`nn.Identity()` replaces the backbone's `fc` layer** so the backbone outputs the 512-d feature vector instead of 1000 ImageNet classes. We read `fc.in_features` before replacing it, so this works for any ResNet variant (512 for resnet18, 2048 for resnet50).
- **Dropout before both heads** (default 0.2) — a simple regulariser to reduce overfitting on a small dataset. The rate comes from the config, not hard-coded.
- **Masking uses `-1e9` not `-inf`** — both make softmax give ~0 probability, but `-inf` can cause NaN in gradients during training. `-1e9` is safe.
- **`mask_table.to(logits.device)`** — the mask is built on CPU in taxonomy.py, but training may run on GPU. This line moves it to match.

**Data flow**
```
image [B,3,224,224]
  → backbone (ResNet-18, fc=Identity) → features [B,512]
  → dropout → features [B,512]
  → sleeve_head Linear(512,5) → sleeve_logits [B,5]
  → length_head Linear(512,9) → length_logits [B,9]
  → apply_mask(sleeve_logits, cats, SLEEVE_MASK) → masked [B,5]
  → apply_mask(length_logits, cats, LENGTH_MASK) → masked [B,9]
```

**Concepts**
- **Transfer learning:** Using a model pretrained on ImageNet (1.2M images, 1000 classes) and replacing only the final layer. The early layers already detect edges, textures and shapes that transfer to garment images.
- **`nn.Identity()`:** A module that returns its input unchanged. By replacing `fc` with it, the backbone's forward pass stops at the feature vector instead of classifying into 1000 ImageNet classes.
- **Two-stage training:** Stage A freezes backbone weights (`requires_grad=False`) and trains only the new heads. Stage B unfreezes everything for fine-tuning with a smaller learning rate on the backbone.

**Likely instructor questions**
1. **Q: Why replace `fc` with `Identity()` instead of just accessing an intermediate layer?**
   A: ResNet's `forward()` runs the full pipeline including `fc`. Replacing `fc` with Identity is the simplest way to get the feature vector without rewriting the forward method.

2. **Q: Why not apply softmax in the model's forward()?**
   A: `CrossEntropyLoss` expects raw logits — it applies log-softmax internally. Adding softmax would double-apply it, breaking the loss computation.

3. **Q: What would happen if you masked after the loss instead of before?**
   A: The loss would penalise the model for not predicting disallowed classes, wasting gradient signal. Masking before the loss means the model only learns from valid options.

4. **Q: Why use `-1e9` instead of `-inf` for masking?**
   A: `-inf` can produce NaN gradients when backpropagating through softmax. `-1e9` is large enough that softmax gives ~0 probability but stays numerically stable.

---

## M4 — Dataset (`src/dataset.py`)

**What was built**
- `src/dataset.py`: loads label CSVs, validates against taxonomy, encodes labels to indices, builds PyTorch Dataset and DataLoaders with train/val split
- `outputs/m4_label_check.png`: 4×4 image grid with labels for visual verification

**Key decisions**
- **Read with `keep_default_na=False`** so pandas doesn't turn the string `"N/A"` into `NaN`. Sleeve "N/A" means "no sleeve for this category" — it's a valid value, not missing data.
- **Skip unlabeled rows** (empty `garment_length`) so we can train on whatever is labeled so far. As labeling progresses, the dataset grows automatically.
- **Sleeve index = -100 for no-sleeve categories.** PyTorch's `CrossEntropyLoss(ignore_index=-100)` will skip these in the loss — the model isn't penalised for sleeve predictions on shorts/trousers/skirts.
- **No random crops** in augmentation — cropping could cut off the hem or cuffs, changing what the true label should be. We use resize, flip, color jitter and mild rotation instead.
- **Rare-class handling in split:** If a garment_length class has fewer than 2 samples, it goes entirely to train (can't stratify with 1 sample). Avoids crashes on partially-labeled data.

**Data flow**
```
labels_p1.csv + labels_p2.csv
  → pd.concat → drop unlabeled → validate → encode indices
  → make_split (80/20 stratified by garment_length)
  → TrackADataset (loads image, applies transforms)
  → DataLoader (batches of 32)
  → (images [32,3,224,224], category_id [32], sleeve_idx [32], length_idx [32])
```

**Concepts**
- **ImageNet normalisation:** The backbone was pretrained on ImageNet, where images were normalised with mean=[0.485, 0.456, 0.406] and std=[0.229, 0.224, 0.225]. We must apply the same normalisation so the features match what the backbone expects.
- **Stratified split:** Ensures each garment_length class appears in both train and val in the same proportion. Without this, rare classes might end up entirely in one split.
- **`ignore_index=-100`:** A PyTorch convention. When CrossEntropyLoss sees a target of -100, it skips that sample entirely — no gradient, no loss contribution. Perfect for categories without sleeves.

**Likely instructor questions**
1. **Q: Why not just drop columns with "N/A" or use NaN for missing sleeves?**
   A: We need to distinguish "this category has no sleeve" (→ ignore in loss) from "not labeled yet" (→ skip the row entirely). -100 and empty string serve these two different purposes.

2. **Q: Why ImageNet mean/std and not compute your own from the garment images?**
   A: The backbone was trained with ImageNet normalisation. Using different values would shift the input distribution away from what the pretrained layers expect, hurting transfer learning.

3. **Q: Why is random cropping dangerous for this task?**
   A: A crop that cuts off the bottom hem could make a "maxi" dress look "knee-length". The label would be wrong for the visible portion. Resize preserves the full garment.

---

## M5 — Losses + Training (`src/losses.py`, `src/train.py`)

**What was built**
- `src/losses.py`: `track_a_loss()` — masks both logit sets by category, then `CrossEntropyLoss` on each; returns total + parts for logging
- `src/train.py`: full training loop with two stages, CSV logging, checkpoint saving, and an `--overfit N` sanity-check mode
- `configs/default.yaml`: all hyperparameters from DESIGN.md §7 (already existed from M1, unchanged)

**Key decisions**
- **Masking happens inside the loss function**, not in the training loop. This guarantees masking is never forgotten — any code that calls `track_a_loss` gets masked logits automatically.
- **`ignore_index=-100` only on the sleeve head.** The length head always has a valid target. The sleeve head uses -100 for categories 7-9 (no sleeve), so CrossEntropyLoss skips those samples.
- **Two-stage training with separate learning rates.** Stage A freezes the backbone and trains only the heads (lr=1e-3). Stage B unfreezes everything — the backbone gets lr=1e-4 (10× smaller) so the pretrained features change slowly, while the heads keep lr=1e-3.
- **Best checkpoint saved by val macro-F1 on garment_length**, not by loss. F1 is the metric that matters for imbalanced classes, and garment_length is the harder task (9 classes vs 5).
- **MPS → CUDA → CPU device selection.** MPS is Apple Silicon GPU (what the team has locally). Training will switch to CUDA on Colab/Kaggle.
- **Overfit mode** (`--overfit 32`): trains on N images with no val split, backbone unfrozen. If train accuracy reaches ~100%, the pipeline is wired correctly (data loads, loss computes gradients, model learns).

**Data flow through training**
```
DataLoader → batch (images [32,3,224,224], cat_ids [32], sleeve_idx [32], length_idx [32])
  → model.forward(images) → sleeve_logits [32,5], length_logits [32,9]
  → track_a_loss:
      apply_mask(sleeve_logits, cat_ids, SLEEVE_MASK) → masked [32,5]
      apply_mask(length_logits, cat_ids, LENGTH_MASK) → masked [32,9]
      CrossEntropyLoss(ignore_index=-100)(masked_sleeve, sleeve_idx) → sleeve_loss
      CrossEntropyLoss()(masked_length, length_idx) → length_loss
      total = sleeve_loss + length_loss
  → optimizer.zero_grad() → loss.backward() → optimizer.step()
```

**Concepts**
- **Overfit test:** If a model can't memorise 32 images, something is wrong in the pipeline — wrong shapes, broken gradients, bad preprocessing. It's the first sanity check before spending hours on a full run.
- **Parameter groups in AdamW:** We pass a list of dicts to the optimiser, each with its own `lr`. This lets the backbone learn 10× slower than the heads, protecting pretrained features from large updates.
- **Macro-F1:** Averages F1 across all classes equally, regardless of class size. A model that only predicts the majority class gets high accuracy but low macro-F1.

**Overfit test result**
- Length accuracy: 100% from step 4 (32 images, 9 classes)
- Sleeve accuracy: ~80-90% (fluctuates due to data augmentation on ~20 valid samples)
- Loss: 3.09 → 0.001 — pipeline is working end-to-end

**Likely instructor questions**
1. **Q: Why is masking done inside the loss function and not in the training loop?**
   A: Putting it in the loss guarantees it's never skipped. If masking were in the loop, someone could forget to call it when writing evaluate.py or predict.py. The loss function is the single place where logits meet targets.

2. **Q: Why not use the same learning rate for the backbone and the heads?**
   A: The backbone has pretrained features that are already useful. A large learning rate would destroy them. The heads are random and need to learn fast. Separate rates let each learn at the right speed.

3. **Q: What does the overfit test prove?**
   A: That the full pipeline is wired correctly: data loads, transforms work, the model produces the right shapes, gradients flow, and the optimiser updates weights. If the model can't memorise 32 images, there's a bug.

4. **Q: Why save the best model by F1 instead of by loss?**
   A: Loss can improve while the model gets worse at rare classes (it focuses on common ones). Macro-F1 weights all classes equally, so the saved model is the one that does best across all garment lengths.

---

## M8 — Predict + Validate (`src/predict.py`, `src/validate_submission.py`)

**What was built**
- `src/predict.py`: loads checkpoint, runs inference on test images with category file, writes submission JSON, auto-validates
- `src/validate_submission.py`: checks every rule from DESIGN.md §2, §3, §6.8 — exits non-zero on any error
- `docs/SUBMISSION_STEPS.md`: step-by-step commands for the 20-minute submission window

**Key decisions**
- **`read_categories()` is the only function to edit** if the test-set category format is unexpected. Supports CSV (with category_id or category name) and JSON (list or dict). Everything else is format-agnostic.
- **Same transforms as validation**, imported from `dataset.py` — not copied. `build_transforms(train=False)` gives resize + ImageNet normalise, no augmentation.
- **`pretrained=False`** when loading the model for inference — we load our own weights from `best.pt`, not ImageNet weights. The architecture is the same (same backbone, dropout, heads).
- **`sleeve_length` omitted for categories 7, 8, 9** — the JSON key is simply not added. For categories 5, 6, 12, 13, masking forces `sleeveless` (only allowed value).
- **`ensure_ascii=False`** in `json.dump` so `¾` is written as the Unicode character, not escaped. The `¾` string comes only from `taxonomy.py`.
- **Auto-validation** at the end of predict.py — the validator runs automatically and prints SUCCESS or FAILED. No chance of submitting an invalid JSON.

**How one image goes from file to JSON entry**
```
test_00001.jpg (file on disk)
  → Image.open().convert("RGB")
  → resize 224×224, ToTensor, ImageNet normalize → [1, 3, 224, 224]
  → model.forward() → sleeve_logits [1,5], length_logits [1,9]
  → apply_mask(sleeve_logits, cat_id=1, SLEEVE_MASK) → masked [1,5]
  → apply_mask(length_logits, cat_id=1, LENGTH_MASK) → masked [1,9]
  → argmax → sleeve_pred=1, length_pred=3
  → SLEEVE_VALUES[1]="short", LENGTH_VALUES[3]="hip"
  → {"image_id": "test_00001.jpg", "category_id": 1,
     "attributes": {"sleeve_length": "short", "garment_length": "hip"}}
```

**Rehearsal result (50 val images, 2-epoch checkpoint)**
- Time: 1.5s for 50 images
- Validator: SUCCESS
- Accuracy vs answer key: length 66%, sleeve 94% (only 2 epochs of training)

**Likely instructor questions**
1. **Q: Why do you set `pretrained=False` when loading the model for inference?**
   A: We're loading our own trained weights from `best.pt`, not ImageNet weights. `pretrained=False` avoids downloading ImageNet weights that would immediately be overwritten by `load_state_dict()`.

2. **Q: What guarantees that the model never predicts a value not allowed for the category?**
   A: `apply_mask()` sets disallowed logits to -1e9 before `argmax`. Since -1e9 is always smaller than any real logit, `argmax` can never pick a disallowed class. The mask comes from `taxonomy.py`, the same source as the validator.

3. **Q: Why is `read_categories()` isolated in one function?**
   A: The test-set category format is unknown until 20:00. By putting all parsing in one function, we can adapt to any format by editing 10 lines, not rewriting the pipeline. The rest of predict.py doesn't care how categories were parsed.
