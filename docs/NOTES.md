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
