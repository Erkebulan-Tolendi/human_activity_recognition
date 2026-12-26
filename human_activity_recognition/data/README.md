# Data

Nothing in this folder except this file is tracked by Git.

| Folder | Content | Created by |
|---|---|---|
| `raw/videos/<class>/` | HMDB51 clips of the five classes (1,209 files, about 340 MB) | `python -m src.data.download` |
| `raw/splits/` | train/test metadata and the authors' official split files | `python -m src.data.download` |
| `processed/metadata.csv` | one row per used clip: path, label, split, source film, fold | `python -m src.data.preprocessing` |
| `processed/clips_*.npy` | 32 resized frames per clip (4.4 GB) | `python -m src.data.preprocessing` |
| `processed/flow_features.csv` | 51 optical-flow features per clip | `python -m src.features.feature_extraction` |
| `processed/embeddings_*.npy`, `activations_*.npy` | outputs of the frozen network parts (1.2 GB) | `python -m src.training.train_dl --stage embed` |

**Source.** Videos: Hugging Face `MichiganNLP/hmdb` (`hmdb51_org.zip`). Train/test metadata:
`Sina272/hmdb51-v3`, which is identical to official HMDB51 split 1 for these classes (checked in code).

**Selection.** Of the 1,209 clips, the 500 that belong to split 1 are used: 70 training and 30 test clips
per class. The split leaves the other 709 unused. 146 of them show the same class from the same film as
a test clip, so adding them to the training data would leak information.

**Licence.** HMDB51 (Kuehne et al., 2011), CC BY 4.0 according to the Hugging Face dataset card.
