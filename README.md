# MEME-Fusion @ CHiPSAL 2026

**How much does the picture add when a Nepali meme already contains text?** We tested eight ways to classify hate speech and sentiment. The strongest model learns how much weight to give the image and its OCR text for each meme.

[Paper PDF](https://www.lrec-conf.org/proceedings/lrec2026/workshops/chipsal/pdf/2026.chipsal-1.31.pdf) · [LREC proceedings](https://lrec.elra.info/lrec2026-ws-chipsal-31) · [DOI](https://doi.org/10.63317/2womrc9pc2b7) · [BibTeX](paper.bib) · [Reproduction guide](docs/reproduction.md)

## Equal contribution

[Samir Wagle](https://github.com/SamirWagle), [Reewaj Khanal](https://github.com/reewajkhanalrk10) and [Abiral Adhikari](https://github.com/abiral-adhikari) **contributed equally to the research, implementation, experiments and paper.**

Team TYT · Department of Computer Science and Engineering, Kathmandu University, Nepal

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

## Start with an offline test

Use Python 3.11. Run commands from the repository root.

```bash
git clone https://github.com/Tri-Yantra-Technologies/MEME-Fusion.git
cd MEME-Fusion
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

After installation, the tests run on CPU with synthetic examples and small randomly initialized Transformers. They check all eight model paths, gradients, label alignment, image masking, checkpoint reload and prediction order.

## Prepare the data

Get the train and test files from the [organizers’ dataset page](https://github.com/therealthapa/chipsal26-memes#dataset). Follow the organizers’ terms. The repository excludes the shared-task data, trained checkpoints and pretrained weights. Keep the evaluation split separate from training.

The examples use these local paths. You can pass your own paths without renaming the files.

```text
data/
  A/
    train/  index_text_train.csv  index_label_train.csv  images/
    test/   index_text_test.csv   images/
  B/
    train/  train.csv  images/
    test/   test.csv   images/
```

- `index` is the exact filename including its extension. Every index must be unique. Separate text and label files are joined by index.
- Training accepts a combined `index,text,label` CSV or a pair of `index,text` and `index,label` CSVs. Text models use the supplied UTF-8 OCR strings. Prediction accepts `index,text`. Image-only models can omit `text`.
- [Task A](https://www.codabench.org/competitions/12090/) uses 0 for non-hate and 1 for hate. [Task B](https://www.codabench.org/competitions/12091/) uses 0 for negative, 1 for neutral and 2 for positive.

## Train and predict

The first run downloads the public encoders used by the selected model. For M7 allow about 3 GB for encoder files and about 1.3 GB for five checkpoints. A CUDA GPU is recommended for training. The CLI selects CUDA when available and otherwise uses CPU. Lower `--batch-size` if memory is limited.

**Task A** uses separate text and label files.

```bash
python -m meme_fusion train --task A --model M7 \
  --csv data/A/train/index_text_train.csv --labels data/A/train/index_label_train.csv \
  --images data/A/train/images --run runs/A-M7

python -m meme_fusion predict --run runs/A-M7 \
  --csv data/A/test/index_text_test.csv --images data/A/test/images \
  --output runs/A-M7/predictions.csv
```

**Task B** uses a combined training file.

```bash
python -m meme_fusion train --task B --model M7 \
  --csv data/B/train/train.csv --images data/B/train/images --run runs/B-M7

python -m meme_fusion predict --run runs/B-M7 \
  --csv data/B/test/test.csv --images data/B/test/images \
  --output runs/B-M7/predictions.csv
```

Each training command needs a new run directory. It writes the best checkpoint per fold and member as `fold-<fold>-<member>.pt`. The completed `run.json` records encoder revisions, settings, best epochs, fold metrics and means. Keep the whole run directory together. Prediction reloads the frozen encoders, restores the trained parameters and averages probabilities.

For [Codabench submission](https://github.com/therealthapa/chipsal26-memes), the CSV contains `index,label` sorted by image index. Package one task at a time with `predictions.csv` at the ZIP root.

```bash
python -m zipfile -c runs/A-M7/submission.zip runs/A-M7/predictions.csv
```

See the [reproduction guide](docs/reproduction.md) for M1–M8, OCR ablation, training settings and verification limits.

## Citation and responsible use

Samir Wagle, Reewaj Khanal and Abiral Adhikari. [MEME-Fusion@CHiPSAL 2026: Multimodal Ablation Study of Hate Detection and Sentiment Analysis on Nepali Memes](https://lrec.elra.info/lrec2026-ws-chipsal-31). Second Workshop on Challenges in Processing South Asian Languages at LREC, Palma, Spain, 16 May 2026, pp. 300–307. [CITATION.cff](CITATION.cff) · [BibTeX](paper.bib)

The dataset may contain hateful material. OCR mistakes, satire and cultural context can change the apparent meaning of a meme. Use these models for research and require human review before acting on any prediction.
