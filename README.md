# MEME-Fusion @ CHiPSAL 2026

**How much does the picture add when a Nepali meme already contains text?** We tested eight ways to classify hate speech and sentiment. The strongest model learns how much weight to give the image and its OCR text for each meme.

[Paper PDF](https://www.lrec-conf.org/proceedings/lrec2026/workshops/chipsal/pdf/2026.chipsal-1.31.pdf) · [LREC proceedings](https://lrec.elra.info/lrec2026-ws-chipsal-31) · [DOI](https://doi.org/10.63317/2womrc9pc2b7) · [BibTeX](paper.bib) · [Reproduction guide](docs/reproduction.md)

## Equal contribution

[Samir Wagle](https://github.com/SamirWagle), [Reewaj Khanal](https://github.com/reewajkhanalrk10) and [Abiral Adhikari](https://github.com/abiral-adhikari) **contributed equally to the research, implementation, experiments and paper.**

Team TYT · Department of Computer Science and Engineering, Kathmandu University, Nepal

[Reproduce the experiments](#reproduce-the-experiments) · [Command-line reference](#command-line-reference) · [Compare the results](#5-compare-your-results) · [Cite the paper](#citation-and-responsible-use)

## Results from the paper

The hybrid model ranked **4th in hate detection** and **5th in sentiment analysis** on the shared-task leaderboard. The numbers below are cross-validation macro-F1 scores from [Tables 3 and 4](https://www.lrec-conf.org/proceedings/lrec2026/workshops/chipsal/pdf/2026.chipsal-1.31.pdf#page=6). A dash marks a result the paper omits.

| Model | Input and combination | A · Hate | B · Sentiment |
|:---|:---|---:|---:|
| M1 | OCR text only | 0.6455 | 0.5881 |
| M2 | Original image only | 0.5952 | 0.4893 |
| M3 | Image with detected text blurred | 0.5535 | — |
| M4 | Concatenated image and text features | 0.6140 | 0.5312 |
| M5 | Mean of image and text class probabilities | 0.6511 | 0.5744 |
| M6 | Three bootstrap models | 0.6267 | — |
| **M7** | **Attention and learned gates over image and OCR text** | **0.6834** | **0.6102** |
| M8 | M7 with blurred image and original OCR text | 0.6436 | — |

For non-hateful memes, M7 raised recall from 0.59 to 0.73 compared with text alone. The text-only model still had higher overall accuracy. Macro-F1 gives both classes equal weight, which makes that trade-off visible.

## How M7 works

```mermaid
flowchart LR
  I[RGB meme] --> C[CLIP ViT-B/32] --> V[512 features] --> P[Visual projection]
  T[OCR text] --> B[BGE-M3] --> L[1024 features] --> Q[Text projection]
  P --> A[Four-head attention]
  Q --> A
  A --> G[Two learned weights]
  G --> H[Weighted features and MLP]
  H --> Y[Hate or sentiment label]
```

Each projection produces a 256-dimensional vector. Attention lets each representation use the other. A softmax gate then assigns two weights that sum to one. The classifier receives both weighted vectors. See the [encoders](meme_fusion/model.py) and [fusion heads](meme_fusion/fusion_models.py).

## Reproduce the experiments

Start with M7 for both tasks to run the main experiment. To repeat every row in Tables 3 and 4, also run the ablations in step 4. Training uses the labeled training split. The separate test split is only needed to generate submissions.

### 1. Install and test

Use Python 3.11 and Bash on Linux or macOS. After cloning, run the remaining commands from the repository root.

```bash
git clone https://github.com/Tri-Yantra-Technologies/MEME-Fusion.git
cd MEME-Fusion
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

After installation, the tests run on CPU with synthetic examples and small randomly initialized Transformers. They check all eight model paths, gradients, label alignment, image masking, checkpoint reload and prediction order.

### 2. Prepare the data

Get the train and test files from the [organizers’ dataset page](https://github.com/therealthapa/chipsal26-memes#dataset). Follow the organizers’ terms. The repository excludes the shared-task data, trained checkpoints and pretrained weights. Keep the evaluation split separate from training.

Extract the files into the layout below or adjust the paths in the commands. Place each image directly in its split’s `images/` directory.

```text
data/
  A/
    train/
      index_text_train.csv
      index_label_train.csv
      images/
    test/
      index_text_test.csv
      images/
  B/
    train/
      train.csv
      images/
    test/
      test.csv
      images/
```

- `index` is the exact filename including its extension. Every index must be unique. Separate text and label files are joined by index.
- Training accepts a combined `index,text,label` CSV or a pair of `index,text` and `index,label` CSVs. Text models use the supplied UTF-8 OCR strings. Prediction accepts `index,text`. Image-only models can omit `text`.
- [Task A](https://www.codabench.org/competitions/12090/) uses 0 for non-hate and 1 for hate. [Task B](https://www.codabench.org/competitions/12091/) uses 0 for negative, 1 for neutral and 2 for positive.

### 3. Train M7 and generate predictions

See the [command-line reference](#command-line-reference) for every flag, its default and the inputs each model needs.

The commands below run five stratified folds with seed 42, batch size 8 and up to 50 epochs. Each class needs at least five training examples. The best validation macro-F1 in each fold determines which checkpoint to keep. Training stops after 10 epochs without improvement.

For a shorter check, change the training flags to `--folds 2` and `--epochs 1` and use a separate run directory such as `runs/A-check` for both commands. This still reads the full input CSV. Use the five-fold settings to compare against the paper.

The first run downloads the public encoders used by the selected model. For M7 allow about 3 GB for encoder files and about 1.3 GB for five checkpoints. A CUDA GPU is recommended for training. The CLI selects CUDA when available and otherwise uses CPU. Lower `--batch-size` if memory is limited.

**Task A** uses separate text and label files.

```bash
python -m meme_fusion train --task A --model M7 --folds 5 --seed 42 --batch-size 8 --epochs 50 \
  --csv data/A/train/index_text_train.csv --labels data/A/train/index_label_train.csv \
  --images data/A/train/images --run runs/A-M7

python -m meme_fusion predict --run runs/A-M7 \
  --csv data/A/test/index_text_test.csv --images data/A/test/images \
  --output runs/A-M7/predictions.csv
```

**Task B** uses a combined training file.

```bash
python -m meme_fusion train --task B --model M7 --folds 5 --seed 42 --batch-size 8 --epochs 50 \
  --csv data/B/train/train.csv --images data/B/train/images --run runs/B-M7

python -m meme_fusion predict --run runs/B-M7 \
  --csv data/B/test/test.csv --images data/B/test/images \
  --output runs/B-M7/predictions.csv
```

Use a fresh run directory for each training command and a new output filename for each prediction. It writes the best checkpoint per fold and member as `fold-<fold>-<member>.pt`. The completed `run.json` records encoder revisions, settings, best epochs, fold metrics and means. Keep the whole run directory together. Prediction reloads the frozen encoders, restores the trained parameters and averages probabilities.

### 4. Run the remaining ablations

Use the same training files for all runs to keep the folds comparable. M1 reads only text, M2 reads only images, and M4–M6 use both. Each command uses the same training defaults as M7. M6 trains three bootstrap models per fold, so it produces 15 checkpoints.

```bash
(
  set -e
  for model in M1 M2 M4 M5 M6; do
    python -m meme_fusion train --task A --model "$model" \
      --csv data/A/train/index_text_train.csv --labels data/A/train/index_label_train.csv \
      --images data/A/train/images --run "runs/A-$model"
  done
  for model in M1 M2 M4 M5; do
    python -m meme_fusion train --task B --model "$model" \
      --csv data/B/train/train.csv --images data/B/train/images --run "runs/B-$model"
  done
)
```

M3 and M8 complete Table 3 for Task A. Install the Tesseract CLI with Nepali and English language data. Check that `tesseract --list-langs` includes `nep` and `eng`. Generate the blurred training images once, inspect a sample and reuse the same folder for both runs. M8 keeps the original OCR text.

```bash
python -m meme_fusion.ablate --csv data/A/train/index_text_train.csv \
  --images data/A/train/images --output data/A/train/blurred

for model in M3 M8; do
  python -m meme_fusion train --task A --model "$model" \
    --csv data/A/train/index_text_train.csv --labels data/A/train/index_label_train.csv \
    --ablated-images data/A/train/blurred --run "runs/A-$model"
done
```

For M3 and M8 submissions, [blur the test images separately](docs/reproduction.md#prepare-m3-and-m8). For the other models, use the prediction command in step 3 with the corresponding run and output paths.

### 5. Compare your results

Run this from the repository root to print the completed experiments. Compare the mean of the five validation macro-F1 scores with Tables 3 and 4. The paper reports **0.6834 for A** and **0.6102 for B** for M7. The ranking comes from the separate blind test evaluation. The original encoder snapshots were not recorded, so exact scores may vary.

```bash
python - <<'PY'
import json
from pathlib import Path

print("Task  Model  Folds  Macro-F1  Accuracy  Run")
for path in sorted(Path("runs").glob("*/run.json")):
    run = json.loads(path.read_text(encoding="utf-8"))
    print(f"{run['task']:<6}{run['model']:<7}{run['folds']:<7}"
          f"{run['mean_macro_f1']:<10.4f}{run['mean_accuracy']:<10.4f}{path.parent}")
PY
```

### 6. Package predictions for Codabench

For [Codabench submission](https://github.com/therealthapa/chipsal26-memes), the CSV contains `index,label` sorted by image index. Package one task at a time with `predictions.csv` at the ZIP root.

```bash
python -m zipfile -c runs/A-M7/submission.zip runs/A-M7/predictions.csv
python -m zipfile -c runs/B-M7/submission.zip runs/B-M7/predictions.csv
```

See the [reproduction guide](docs/reproduction.md) for M1–M8, OCR ablation, training settings and verification limits.

## Command-line reference

Use `-h` or `--help` to print the available options and exit. Put the flag after the command you want to inspect.

```bash
python -m meme_fusion --help
python -m meme_fusion train --help
python -m meme_fusion predict --help
python -m meme_fusion.ablate --help
```

### Shared training and prediction flags

| Flag | Required or default | What it does |
|---|---|---|
| `--csv FILE` | Required | Reads the training or prediction CSV. Each row needs a unique `index`. Include `text` for models that use OCR. |
| `--run DIR` | Required | Training creates a new directory for checkpoints and `run.json`. Prediction loads those files from an existing run. |
| `--images DIR` | Depends on model | Reads original images by filename from the CSV’s `index` column. |
| `--ablated-images DIR` | Required for M3 and M8 | Reads images with text blurred. Use this image flag alone for both training and prediction. |
| `--batch-size N` | `8` | Processes this many examples per batch. Use a positive integer. Lower it if memory is limited. |
| `--device DEVICE` | `cuda` if available, otherwise `cpu` | Choose `cpu`, `cuda` for a CUDA GPU, or `mps` for a supported Mac. Select `mps` explicitly to use it. |

**Choose the inputs for your model.** The CSV columns below are needed for prediction and training. Training also requires labels, either in the same CSV or via `--labels`.

| Model | CSV columns | Image flag |
|---|---|---|
| M1 | `index,text` | Omit both image flags. M1 ignores `--images`. |
| M2 | `index` | `--images` |
| M3 | `index` | `--ablated-images` |
| M4, M5, M6, M7 | `index,text` | `--images` |
| M8 | `index,text` | `--ablated-images` with the original OCR text in the CSV |

### Training only

`python -m meme_fusion train` trains one model configuration across all folds. Add these options to the [shared flags](#shared-training-and-prediction-flags).

| Flag | Required or default | What it does |
|---|---|---|
| `--task TASK` | Required | Selects `A` for binary hate detection or `B` for three-class sentiment analysis. |
| `--model MODEL` | `M7` | Selects one of [M1 through M8](#results-from-the-paper). Use the uppercase ID. |
| `--labels FILE` | Required if `--csv` lacks `label` | Joins a separate `index,label` file by filename. Both files must contain the same IDs. Omit this flag if the input CSV already includes labels. |
| `--epochs N` | `50` | Caps training epochs per fold and ensemble member. Use a positive integer. Training can stop earlier after 10 epochs without improvement. |
| `--folds N` | `5` | Sets the number of stratified folds. Choose at least 2 and at most the number of examples in the smallest class. |
| `--seed N` | `42` | Sets the random seed for the split and training. Use a small nonnegative integer. Keep the seed and training row order fixed when comparing models. |

### Prediction only

`python -m meme_fusion predict` reads the task and model from `--run` and averages checkpoint probabilities. Use the [shared flags](#shared-training-and-prediction-flags) with the test data and supply the output path.

| Flag | Required or default | What it does |
|---|---|---|
| `--output FILE` | Required | Writes a new CSV with `index,label` sorted by filename. Choose a file that does not already exist, such as `runs/A-M7/predictions.csv`. |

### Image ablation

`python -m meme_fusion.ablate` uses Tesseract to blur detected words for M3 and M8. Run it separately for each split. See [step 4](#4-run-the-remaining-ablations) for the language packs and example commands.

| Flag | Required or default | What it does |
|---|---|---|
| `--csv FILE` | Required | Lists the filenames to process in the `index` column. |
| `--images DIR` | Required | Points to the original images for this split. |
| `--output DIR` | Required | Creates a new directory and saves blurred copies under the original filenames. Pass this directory to `--ablated-images`. |

## Citation and responsible use

Samir Wagle, Reewaj Khanal and Abiral Adhikari. [MEME-Fusion@CHiPSAL 2026: Multimodal Ablation Study of Hate Detection and Sentiment Analysis on Nepali Memes](https://lrec.elra.info/lrec2026-ws-chipsal-31). Second Workshop on Challenges in Processing South Asian Languages at LREC, Palma, Spain, 16 May 2026, pp. 300–307. [CITATION.cff](CITATION.cff) · [BibTeX](paper.bib)

The dataset may contain hateful material. OCR mistakes, satire and cultural context can change the apparent meaning of a meme. Use these models for research and require human review before acting on any prediction.
