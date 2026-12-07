# Submission Steps — 7 Dec 20:00

You have 20 minutes. Follow these steps in order.

## Before 20:00 (do now)

1. Make sure `outputs/default/best.pt` and `outputs/default/config.yaml` exist from a full training run (M6).
2. Confirm predict.py works on the rehearsal: `PYTHONPATH=. python3 -m src.predict --checkpoint outputs/default/best.pt --config outputs/default/config.yaml --images outputs/rehearsal/test --categories outputs/rehearsal/categories.csv --group G03 --out test_rehearsal.json`

## At 20:00 — test set released

### Step 1: Download the test set (~1 min)
Download and unzip the test images + category file into a known folder, e.g. `data/test/`.

### Step 2: Check the category file format (~1 min)
Open the category file. If it's:
- **CSV with `image_id` + `category_id` columns** → ready to go, no changes needed
- **CSV with `image_id` + `category` (name) column** → ready to go, predict.py handles it
- **JSON list or dict** → ready to go, predict.py handles it
- **Something else** → edit the `read_categories()` function in `src/predict.py` (line ~56). It just needs to return `{image_id_string: category_id_int}`.

### Step 3: Run prediction (~2 min)
```
PYTHONPATH=. python3 -m src.predict \
  --checkpoint outputs/default/best.pt \
  --config outputs/default/config.yaml \
  --images data/test/ \
  --categories <path_to_category_file> \
  --group G03 \
  --out G03_A_submission.json
```

Replace `G03` with your actual group number. Replace `data/test/` and the categories path with the real paths.

The script automatically runs the validator at the end. If it says **SUCCESS**, go to step 4. If it says **FAILED**, read the errors and fix.

### Step 4: Quick sanity check (~1 min)
```
head -20 G03_A_submission.json
```
Spot-check: `track` is `"A"`, group_id looks right, predictions have the right image names, `sleeve_length` is absent for shorts/trousers/skirts (cats 7-9).

### Step 5: Submit
Upload `G03_A_submission.json` per the instructor's instructions.

## If something goes wrong

| Problem | Fix |
|---|---|
| `KeyError` in `read_categories` | The category file format is unexpected. Open it, see the columns/keys, edit `read_categories()` |
| `FileNotFoundError` on images | Check the image directory path. Images might be in a subfolder. Check filenames (`.jpg` vs `.png`) |
| Validator says "not allowed for category" | The model predicted a value outside the mask — this shouldn't happen with masking. Re-check the checkpoint matches the config |
| Takes too long | Use GPU (Colab/Kaggle), or reduce image count in batches |
