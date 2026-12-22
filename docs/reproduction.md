# Reproducing the experiments

[Setup and commands](../README.md) · [Paper PDF](https://www.lrec-conf.org/proceedings/lrec2026/workshops/chipsal/pdf/2026.chipsal-1.31.pdf)

## Choose a model

Use the same model ID in `train --model` and the run directory name. Prediction reads the ID from `run.json`.

| ID | Training and prediction inputs | Combination |
|---|---|---|
| M1 | OCR text, omit image flags | BGE-M3 and an MLP |
| M2 | `--images`, no text required | CLIP and an MLP |
| M3 | `--ablated-images`, no text required | M2 after blurring detected words |
| M4 | `--images` and OCR text | Concatenated features and an MLP |
| M5 | `--images` and OCR text | Separate heads, equal probability vote |
| M6 | `--images` and OCR text | Three hybrid models per fold trained on bootstrap samples |
| M7 | `--images` and OCR text | Attention, gating and an MLP |
| M8 | `--ablated-images` and OCR text | M7 after blurring detected words |

### Prepare M3 and M8

Install the Tesseract command-line program and its Nepali (`nep`) and English (`eng`) language packs. Confirm both appear in `tesseract --list-langs`. Only this step uses Tesseract.

```bash
python -m meme_fusion.ablate --csv data/A/train/index_text_train.csv \
  --images data/A/train/images --output data/A/train/blurred

python -m meme_fusion.ablate --csv data/A/test/index_text_test.csv \
  --images data/A/test/images --output data/A/test/blurred

python -m meme_fusion train --task A --model M8 \
  --csv data/A/train/index_text_train.csv --labels data/A/train/index_label_train.csv \
  --ablated-images data/A/train/blurred --run runs/A-M8

python -m meme_fusion predict --run runs/A-M8 \
  --csv data/A/test/index_text_test.csv --ablated-images data/A/test/blurred \
  --output runs/A-M8/predictions.csv
```

The [ablation utility](../meme_fusion/ablate.py) creates a new directory, preserves filenames and blurs word boxes. Inspect a sample for missed text. Use the original OCR strings for M8. Historical experiments also used EasyOCR and OpenCV inpainting. This release follows the Tesseract and Gaussian blur method in Section 3.3.3 of the paper. The blur radius of 12 pixels is an implementation choice.

## From the paper to the code

| Paper | Implementation |
|---|---|
| Sections 3.1–3.3 | [Data](../meme_fusion/data.py) preserves raw OCR, resizes the shorter image edge to 224, crops centrally and uses ImageNet channel statistics. |
| Section 4.1 | [Encoders](../meme_fusion/model.py) use the last two CLIP vision blocks, final normalization and visual projection, and the last four BGE-M3 blocks for fine-tuning. Text uses 77 tokens including padding, masked mean pooling and L2 normalization. |
| Section 4.2 and Figure 1 | [Heads](../meme_fusion/fusion_models.py) implement the baselines and hybrid fusion. M7 stacks the projections as two tokens for four-head self-attention. |
| Sections 4.3 and 5 | [Training and prediction](../meme_fusion/train.py) implement stratified folds, macro-F1 selection, accuracy and checkpoint averaging. |

The paper reports five-fold stratified cross-validation. Each fold computes class weights from its training labels as `(largest class count / class count) ** 0.3`. Training uses AdamW with learning rate `2e-5`, weight decay `0.01`, dropout `0.5` and label smoothing `0.1`. The scheduler halves the learning rate on a macro-F1 plateau with patience 5. Training stops after 10 epochs without improvement.

The release defaults to seed 42, batch size 8 and up to 50 epochs. Override these with `--seed`, `--batch-size` and `--epochs`. It uses the same optimizer settings for all ablations. For M6, the [team configuration](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/blob/3958f4757c09fe722e53e629436d8f2333b33834/configs/m6_late_bagging.yaml) specifies hybrid base models. Each member resamples only the training portion of its fold, with replacement and stratification. The held-out fold stays unchanged.

The pinned [CLIP](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268) and [BGE-M3](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) revisions identify the weights used to verify this release. The original training snapshots were not recorded. The CLIP checkpoint also includes a text tower. Transformers can report unused text weights because only the vision tower is loaded.

### Verification limits

During release verification, we decoded 1,068 training images and 134 test images for A, and 1,194 training images and 133 test images for B. IDs were unique within each file and disjoint between training and test within each task. These counts describe the local files used for validation.

Both tasks completed a CPU smoke test using the full pretrained encoders, two training examples per class, two folds, one epoch and two test examples. This checks training, saving, reloading and CSV export. The scores in the README come from the paper. A full repeat of the original training and blind evaluation would require the corresponding data, splits, compute and organizer access.

## Team history

The [published paper](https://www.lrec-conf.org/proceedings/lrec2026/workshops/chipsal/pdf/2026.chipsal-1.31.pdf#page=1) credits all three authors equally. These commits illustrate specific implementation work.

| Author | Examples in the preserved history |
|---|---|
| [Samir Wagle](https://github.com/SamirWagle) | [Multimodal training framework](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/c9a325528c23f6106f04cd1f5137ad113a73be47) and [experiment configurations](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/3958f4757c09fe722e53e629436d8f2333b33834) |
| [Reewaj Khanal](https://github.com/reewajkhanalrk10) | [Meme text and image splitter](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/063607bb3a08bde533d6f3515cc50e631eb69b39) and [OCR preprocessing](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/0ac4e6e04cd2a0f665f036bd5c9eb743a8383165) |
| [Abiral Adhikari](https://github.com/abiral-adhikari) | [Ablation setup and fusion heads](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/16fe82d970fbf63f2757015a88d631b48f46ab3c) and [partial fine-tuning](https://github.com/Tri-Yantra-Technologies/MEME-Fusion/commit/1330e9f8efe6c2e965d02367e98c96173481d8bf) |

The [source notice](upstream-LICENSE) is preserved as supplied with the development code.
