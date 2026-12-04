# CLAUDE.md — SEN4107 Track A

University group project: predict `sleeve_length` and `garment_length` for cropped garment images with a given category (1–13).

**Read `docs/DESIGN.md` before doing anything.** It is the spec. If a request conflicts with it, say so and ask before changing either.

## Deadlines (hard)

- 7 Dec, 20:00–20:20: test JSON submission (M8 must be dry-run before)
- **8 Dec, before 08:30: report PDF + training `.py` file uploaded.** Missing either = score 0.
- 8 Dec from 08:30: 15-minute online presentation (dataset + labeling; architecture visualization, loss, training scheme; training metrics)

Order of priority if time runs short: M1–M8 and M10 first, M9 last.

## Git

Never run `git commit` or `git push`. When a milestone is done, list the changed files and propose a commit message. The student reviews the diff and commits.

## How to work in this repo

1. **One milestone at a time** (DESIGN.md §8). Say which milestone you are on. Stop when its "done when" check passes, show the evidence (command run, output), and wait for the go-ahead before starting the next one.
2. **The team must be able to defend every line.** Follow the "Understanding protocol" below for every milestone. A milestone is not done until the understanding check is done.
3. **Taxonomy is fixed.** Value strings, index order and the category table live only in `src/taxonomy.py` and must match DESIGN.md §3 exactly. Never hard-code a label string anywhere else.
4. **Masking everywhere.** Logits are masked by category before the loss and before argmax. Never output a value that is not allowed for the category.
5. **Hyperparameters come from `configs/*.yaml`**, never hard-coded in scripts.
6. **Ask before** adding a dependency outside `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `pyyaml`, `pillow`, `tqdm`.
7. **Don't touch** `reference/resnet_scratch.py` (educational only) or anything in `data/`, except reading it.
8. **Keep it simple.** No extra frameworks (Lightning, Hydra, W&B) and no abstractions the spec doesn't ask for.
9. When something fails, show the error and explain the likely cause before changing code.

## Understanding protocol (every milestone)

The student working with you must be able to explain and defend every file, function and design choice to an instructor, without notes. Optimise for their understanding, not only for working code.

**Before writing code**
- In 5–10 lines, explain the plan for the milestone: which files, what each one does, how they connect to the previous milestones.
- Name any concept the milestone depends on that hasn't come up yet (for example `ignore_index`, the ImageNet normalisation constants, stratified split) and explain it in 2–3 sentences, tied to this project.

**While writing code**
- Keep functions short (about 30 lines max) with one job each, so each can be explained on its own.
- Comments explain **why**, not what. Example: `# -100 = no sleeve label (categories 7–9); CrossEntropyLoss skips these`.
- No unexplained "magic": every constant (`-1e9`, `0.485`, `-100`, learning rates) gets a one-line reason in a comment or in the config.
- Prefer clear code over clever code: no one-liners that need decoding, and no tricks the course hasn't covered unless they are explained.

**After writing code: the walkthrough**
1. Walk through each new file top to bottom in plain language: what goes in, what comes out, why it's built this way, and what would break if it were done differently.
2. Show how data flows through it with real shapes, e.g. `image [32,3,224,224] → features [32,512] → length logits [32,9]`.
3. Append a section for this milestone to `docs/NOTES.md`:
   - What was built (2–3 lines)
   - Key decisions and the reason for each
   - Concepts used, each in one or two sentences
   - 3–5 **likely instructor questions with short answers**
4. Ask the student 2–3 check questions about the code you just wrote (e.g. "Why is the mask applied before the loss and not only at prediction?"). Wait for their answers. If an answer is wrong or vague, explain again with a different angle. Don't move to the next milestone until they've answered correctly.

**If the student asks you to just write something quickly**
Do it, but still give the walkthrough and the NOTES.md entry. Never skip those.

## Commands

- Train: `python -m src.train --config configs/default.yaml`
- Evaluate: `python -m src.evaluate --run outputs/<run_name>`
- Predict: `python -m src.predict --checkpoint outputs/<run_name>/best.pt --images <dir> --categories <file> --group G<nn> --out G<nn>_A_submission.json`
- Validate: `python -m src.validate_submission <json> --images <dir>`
- Tests: `python -m pytest tests/`

## Environment

Training runs on Google Colab or Kaggle (GPU). Code must also run on CPU for small tests.
