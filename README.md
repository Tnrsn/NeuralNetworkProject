# SEN4107 Track A — Clothing Attribute Prediction

Predict `sleeve_length` and `garment_length` for cropped garment images, given the garment category (1–13).

## Setup

```bash
pip install -r requirements.txt
```

## Usage of the scripts

```bash
# Train
python -m src.train --config configs/default.yaml
python -m src.train --config configs/default.yaml --overfit 32

# Evaluate
python -m src.evaluate --run outputs/<run_name>

# Predict (test set)
#For Windows
python -m src.predict --checkpoint outputs/default/best.pt --config outputs/default/config.yaml --images outputs/rehearsal/test --categories outputs/rehearsal/categories.csv --out submission.json
#For Macos

# Validate submission
python -m src.validate_submission submission.json --images <test_dir>
or
python -m src.validate_submission <json> --images <dir>

# Run tests
python -m pytest tests/
```

See `docs/DESIGN.md` for the full specification.
