# SEN4107 Track A — Design Spec

Clothing attribute prediction, Track A: predict **`sleeve_length`** and **`garment_length`** for a cropped garment image whose **category (1–13)** is given.

This document is the single source of truth for the codebase. If code and this spec disagree, the spec wins. Change the spec first, then the code.

---

## 1. Scope

**In scope**
- Labeled training set built from the provided Zara images (plus optional DeepFashion2 / other open images, labeled by us)
- One model: pretrained CNN backbone + two classification heads + category mask
- Training, validation, evaluation artifacts for the report
- Inference script that writes the submission JSON, plus a validator for that JSON

**Out of scope**
- Track B attributes (`neckline_type`, `closure_type`)
- Garment detection or category prediction: the category is **given** for every image, never predicted
- Training the from-scratch ResNet in `reference/` (kept for explanation only, see §9)

---

## 2. Task definition

| Item | Value |
|---|---|
| Input | One RGB image, already cropped to the garment, plus its `category_id` (int 1–13) |
| Output | `sleeve_length` (if applicable to the category) and `garment_length` |
| Scoring | Predictions compared to hidden labels; an inapplicable or invalid attribute counts as wrong |
| Submission | One JSON file, `G<nn>_A_submission.json`, 20-minute window after the test set is released (7 Dec, 20:00–20:20) |
| Course deliverables | **Before 08:30 on 8 Dec:** report PDF (Overleaf IEEE template) **and the training code as a `.py` file**. Missing either = not allowed to present = score 0 |
| Presentation | 8 Dec, online, 15 min max, random order. Must cover: (i) dataset + labeling process, (ii) model architecture **visualization**, loss function, training scheme, (iii) training performance metrics |

### 2.1 What this means for the code
- `src/train.py` is the file the instructor reads. It must be readable top to bottom: a short docstring at the top (what it trains, how to run it, which config) and clearly named sections (data, model, loss, training loop, logging).
- If the instructor expects **one standalone file**, M10 produces `submission/train_track_a.py`, which inlines `taxonomy`, `dataset`, `model`, `masking` and `losses` into one runnable file with the same behaviour. (Open question: ask whether a single file is required.)
- `evaluate.py` must save every figure the presentation needs: training curves, confusion matrices, failure examples.
- An **architecture figure** (backbone → 512-d features → two heads → category mask → outputs) is needed for the report and slides. M7 also produces `outputs/<run_name>/eval/architecture.png`, or a diagram description the team can draw.

---

## 3. Taxonomy (exact strings — do not change)

All values are **lowercase, exactly as written below**, including spaces.

### 3.1 Value lists and index order

The index order is fixed. Training, evaluation and inference must all use these lists from `src/taxonomy.py`.

```
SLEEVE_VALUES = ["sleeveless", "short", "elbow", "¾", "long"]                    # 5
LENGTH_VALUES = ["cropped", "waist", "above hip", "hip", "above knee",
                 "knee", "midi", "maxi", "floor"]                                   # 9
```

> Open question: the brief writes the three-quarter value as `¾` (a single Unicode character). Confirm with the instructor whether the JSON should contain `¾` or `3/4`. Keep it as **one constant** in `taxonomy.py` so it can be changed in one place. Write JSON with UTF-8 and `ensure_ascii=False` so `¾` is not escaped.

### 3.2 Categories

| id | Category | Sleeve allowed | Length allowed |
|---|---|---|---|
| 1 | short sleeve top | short, elbow | cropped, waist, above hip, hip, above knee, knee |
| 2 | long sleeve top | ¾, long | cropped, waist, above hip, hip, above knee, knee |
| 3 | short sleeve outwear | short, elbow | hip, above knee, knee, midi, maxi, floor |
| 4 | long sleeve outwear | ¾, long | hip, above knee, knee, midi, maxi, floor |
| 5 | vest | sleeveless | cropped, waist, above hip, hip, above knee, knee |
| 6 | sling | sleeveless | cropped, waist, above hip, hip |
| 7 | shorts | — (key omitted) | above knee, knee |
| 8 | trousers | — (key omitted) | midi, maxi, floor |
| 9 | skirt | — (key omitted) | above knee, knee, midi, maxi, floor |
| 10 | short sleeve dress | short, elbow | above knee, knee, midi, maxi, floor |
| 11 | long sleeve dress | ¾, long | above knee, knee, midi, maxi, floor |
| 12 | vest dress | sleeveless | above knee, knee, midi, maxi, floor |
| 13 | sling dress | sleeveless | above knee, knee, midi, maxi, floor |

### 3.3 Derived rules

- `HAS_SLEEVE[c]` is false for categories 7, 8, 9. For these, the `sleeve_length` key is **omitted** from the JSON and ignored in the loss.
- Categories 5, 6, 12, 13 have exactly one sleeve option (`sleeveless`). The mask forces it, so no learning is needed.
- `SLEEVE_MASK`: bool tensor of shape `[14, 5]` (row 0 unused, so that `mask[category_id]` works directly). `LENGTH_MASK`: bool tensor of shape `[14, 9]`. Both are built from the table above, in `taxonomy.py`, and nowhere else.

---

## 4. Repository layout

```
.
├── CLAUDE.md                  # rules for Claude Code
├── docs/
│   ├── DESIGN.md              # this file
│   ├── NOTES.md               # per-milestone explanations + likely instructor questions (study guide)
│   └── LABELING_GUIDE.md      # human labeling protocol (written by the team)
├── data/                      # NOT committed (in .gitignore)
│   ├── images/                # all training images, flat folder
│   └── labels.csv             # see §5
├── reference/
│   └── resnet_scratch.py      # team's from-scratch ResNet-50, educational only
├── src/
│   ├── taxonomy.py            # value lists, category table, masks (§3)
│   ├── dataset.py             # Dataset + transforms + split (§6.1)
│   ├── model.py               # backbone + two heads (§6.2)
│   ├── masking.py             # apply masks to logits (§6.3)
│   ├── losses.py              # combined loss (§6.4)
│   ├── train.py               # training entry point (§6.5)
│   ├── evaluate.py            # metrics, curves, confusion matrix, failure cases (§6.6)
│   ├── predict.py             # test folder -> submission JSON (§6.7)
│   └── validate_submission.py # checks a JSON against §3 and §2 (§6.8)
├── configs/
│   └── default.yaml           # all hyperparameters (§7)
├── tests/                     # pytest: taxonomy/masks, shapes, JSON validator
├── outputs/                   # NOT committed: checkpoints, logs, plots
├── requirements.txt
└── README.md
```

---

## 5. Data contract

### 5.1 `data/labels.csv`

| Column | Type | Rule |
|---|---|---|
| `image` | str | File name inside `data/images/`, unique |
| `category_id` | int | 1–13 |
| `sleeve_length` | str or empty | Empty for categories 7–9; otherwise one of the allowed values for the category |
| `garment_length` | str | One of the allowed values for the category |
| `source` | str | `zara`, `deepfashion2`, or another source name |
| `product_id` | str, optional | Same product photographed several times gets the same id (used for the split) |

Rows with `skip` labels (unjudgeable images) are removed before training, not encoded.

### 5.2 Data checks (`dataset.py` must run these on load and fail loudly)

- Every `image` exists on disk
- Every `category_id` is 1–13
- Every label value is in the allowed set for its category (§3.2)
- Prints class counts per attribute and per category

### 5.3 Image assumptions

Training images must look like test images: **cropped to the garment**. If a source gives full photos, crop them before they enter `data/images/`.

---

## 6. Components

Each component lists **what it does, inputs and outputs**. Implementation details are left to the code.

### 6.1 `dataset.py`
- `TrackADataset(df, image_dir, transform)` → each item returns `image` (float tensor `[3, 224, 224]`), `category_id` (long), `sleeve_idx` (long, **`-100` when the category has no sleeve**), `length_idx` (long)
- `build_transforms(train: bool)`
  - Both: resize to 224×224, `ToTensor`, ImageNet mean/std normalisation
  - Train only: horizontal flip, mild colour jitter, small rotation (≤ 10°)
  - **Never** use random crops that could cut off the hem or cuffs, because that changes the true label
- `make_split(df, val_frac=0.2, seed=42)` → train/val DataFrames, stratified by `garment_length`, grouped by `product_id` when present (no product in both splits)

### 6.2 `model.py`
- `TrackAModel(backbone="resnet18", pretrained=True)`
  - Backbone from `torchvision.models` with ImageNet weights, `fc` replaced by `nn.Identity()`
  - `sleeve_head`: `Linear(feat_dim, 5)`; `length_head`: `Linear(feat_dim, 9)`; optional dropout before the heads
  - `forward(x)` → `(sleeve_logits [B,5], length_logits [B,9])`, raw logits, **no softmax**
- `set_backbone_trainable(model, trainable: bool)` for freeze/unfreeze

### 6.3 `masking.py`
- `apply_mask(logits, category_ids, mask_table)` → logits where disallowed classes are set to a large negative number (e.g. `-1e9`)
- Used **in training (before the loss) and in prediction (before argmax)**

### 6.4 `losses.py`
- `track_a_loss(sleeve_logits, length_logits, sleeve_idx, length_idx, category_ids, weights=None)`
  - Masks both logit sets, then `CrossEntropyLoss(ignore_index=-100)` on sleeve plus `CrossEntropyLoss` on length; returns the sum plus each part separately (for logging)
  - Optional class weights for each head, computed from training-set counts

### 6.5 `train.py`
- Reads `configs/default.yaml`; command: `python -m src.train --config configs/default.yaml`
- **Stage A:** backbone frozen, heads only, `epochs_frozen` epochs, `lr_heads`
- **Stage B:** everything unfrozen, `epochs_finetune` epochs, `lr_backbone` for the backbone and `lr_heads` for the heads
- Every epoch, logs to `outputs/<run_name>/log.csv`: train/val loss (total and per head), val accuracy and macro-F1 per head
- Saves `best.pt` by validation macro-F1 on `garment_length`, plus the config used
- Fixed random seed; uses the GPU if available

### 6.6 `evaluate.py`
Takes a checkpoint and the validation split and writes to `outputs/<run_name>/eval/`:
- `curves.png`: loss and accuracy per epoch, train vs val, both heads
- `confusion_length.png` and `confusion_sleeve.png`
- `per_class.csv`: precision / recall / F1 per value
- `baseline.txt`: majority-class-per-category accuracy, for comparison
- `failures/`: the 20 most confident wrong predictions, saved as images with true vs predicted labels in the file name

### 6.7 `predict.py`
- `python -m src.predict --checkpoint ... --images <test_dir> --categories <file> --group G03 --out G03_A_submission.json`
- The format of the category file is unknown until the test set is released. Write a small adapter function so the format can be changed in one place.
- For each image: mask, argmax, map index to string via `taxonomy.py`
- Builds exactly:

```json
{
  "group_id": "G03",
  "track": "A",
  "predictions": [
    {"image_id": "test_00001.jpg", "category_id": 1,
     "attributes": {"sleeve_length": "short", "garment_length": "hip"}},
    {"image_id": "test_00042.jpg", "category_id": 7,
     "attributes": {"garment_length": "above knee"}}
  ]
}
```

- `image_id` and `category_id` copied unchanged; `sleeve_length` omitted for categories 7–9
- Runs `validate_submission.py` at the end and refuses to report success if validation fails

### 6.8 `validate_submission.py`
Checks a JSON file and exits non-zero on any error:
- Top-level keys and `track == "A"`; `group_id` matches `G\d\d`
- Every image in the test folder appears exactly once
- Attribute keys are allowed for the category (no `sleeve_length` for 7–9, nothing besides the two Track A keys)
- Every value is an allowed value for the category, exact string match

---

## 7. Default configuration (`configs/default.yaml`)

| Key | Default | Note |
|---|---|---|
| `backbone` | `resnet18` | try `resnet50` only if 18 underfits |
| `image_size` | 224 | |
| `batch_size` | 32 | |
| `epochs_frozen` | 5 | Stage A |
| `epochs_finetune` | 15 | Stage B |
| `optimizer` | AdamW | |
| `lr_heads` | 1e-3 | |
| `lr_backbone` | 1e-4 | |
| `weight_decay` | 1e-4 | |
| `dropout` | 0.2 | before heads |
| `label_smoothing` | 0.0 | try 0.1 if overfitting |
| `class_weights` | false | try true for `garment_length` |
| `val_frac` | 0.2 | |
| `seed` | 42 | |

Every experiment = a copy of this file with **one** change, and a new `run_name`.

---

## 8. Milestones (build in this order)

Each milestone ends with a check. Do not start the next one until it passes.

Every milestone has two checks: the technical one in the table below, **and** an understanding check. For the understanding check, the student can explain the milestone's code and decisions without notes, and its entry in `docs/NOTES.md` (what was built, decisions, concepts, likely instructor questions) is written. See the "Understanding protocol" in `CLAUDE.md`.

| # | Milestone | Done when |
|---|---|---|
| M1 | Repo skeleton, `requirements.txt`, `.gitignore`, scratch ResNet moved to `reference/` | `pip install -r requirements.txt` works; folder layout matches §4 |
| M2 | `taxonomy.py` | A unit test checks every row of §3.2 against the masks, and checks that 7–9 have no sleeve |
| M3 | `model.py` + `masking.py` | Random input `[2,3,224,224]` gives `[2,5]` and `[2,9]`; masked logits put no probability on disallowed classes |
| M4 | `dataset.py` with a small `labels.csv` (even 50 rows) | One batch loads with the right shapes; a 4×4 image grid with labels drawn on it looks correct; §5.2 checks pass |
| M5 | `losses.py` + `train.py` | The model overfits 32 images to near-100% train accuracy (proves the pipeline is wired correctly) |
| M6 | Full training run on the real dataset | Val accuracy beats `baseline.txt` on both heads; `log.csv` and `best.pt` saved |
| M7 | `evaluate.py` | All files in §6.6 produced |
| M8 | `predict.py` + `validate_submission.py` | Dry run on the val images renamed `test_00001.jpg…` produces a valid JSON in under 5 minutes |
| M10 | Code submission file (§2.1) | `submission/train_track_a.py` (or `src/train.py` if multiple files are allowed) runs from a clean checkout and reproduces the M6 result; it is uploaded before 08:30 on 8 Dec |
| M9 | Experiments (§7, one change each) | Results table in `outputs/experiments.csv`: run name, change, val acc / macro-F1 per head |

---

## 9. Decisions and why (for the report)

| Decision | Reason |
|---|---|
| Pretrained ResNet-18, fine-tuned | The dataset is small (hundreds to low thousands of images); training from scratch would overfit. ImageNet features (edges, textures, shapes) transfer to garments. |
| One shared backbone, two heads | Both attributes use the same visual features; one forward pass gives both answers. |
| Category mask in training and inference | The category is given, and the taxonomy forbids some values per category. Masking makes invalid predictions impossible and removes impossible classes from the loss. |
| Two-stage training (frozen, then fine-tune) | The new heads start random; training them first protects the pretrained features from large early gradients. |
| Macro-F1 for model selection | Classes are imbalanced; accuracy alone can reward always predicting common classes. |
| Scratch ResNet kept in `reference/` | Shows understanding of the architecture; not used for training. Optional experiment: scratch vs pretrained. |

---

## 10. Open questions

- [ ] `¾` vs `3/4` in the JSON (ask the instructor)
- [ ] Format of the category labels delivered with the test set
- [ ] Are the provided Zara training images already cropped like the test images?
- [ ] Group number for the file name
- [ ] Must the training code be one single `.py` file, or can it import from `src/`? (ask the instructor)
