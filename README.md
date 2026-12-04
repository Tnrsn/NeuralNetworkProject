# SEN4107 Track A — Clothing Attribute Prediction

Predict `sleeve_length` and `garment_length` for cropped garment images, given the garment category (1–13).

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Train
python -m src.train --config configs/default.yaml

# Evaluate
python -m src.evaluate --run outputs/<run_name>

# Predict (test set)
python -m src.predict --checkpoint outputs/<run_name>/best.pt \
    --images <test_dir> --categories <file> \
    --group G<nn> --out G<nn>_A_submission.json

# Validate submission
python -m src.validate_submission <json> --images <dir>

# Run tests
python -m pytest tests/
```

See `docs/DESIGN.md` for the full specification.
