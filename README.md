# Amharic VITS Text-to-Speech

End-to-end VITS (Kim, Kong and Son, 2021, https://arxiv.org/abs/2106.06103) for Amharic,
based on https://github.com/jaywalnut310/vits (MIT licence, see `LICENSE`).

## Layout

| Path | Purpose |
|---|---|
| `models.py`, `modules.py`, `attentions.py`, `transforms.py`, `commons.py` | VITS model |
| `train.py`, `losses.py`, `data_utils.py`, `mel_processing.py`, `utils.py`, `hf_sync.py` | Training and backup |
| `text/` | Amharic symbols, cleaner and number spelling |
| `monotonic_align/` | Alignment search (Cython) |
| `configs/amharic_base.json` | Settings |
| `scripts/` | Data preparation, checks and evaluation |
| `infer_amharic.py` | Text to speech |
| `kaggle_amharic_vits_training.ipynb`, `colab_amharic_vits_training.ipynb` | Training notebooks |
| `tests/` | Tests |

## Setup

```sh
pip install -r requirements.txt   # plus a PyTorch build that matches your GPU
python monotonic_align/setup.py build_ext --inplace
python -m unittest tests.test_amharic_vits
```

## Training on Kaggle

1. Attach the Amharic dataset (CSV with `speaker,wav_id,transcription`, and a `wav/` folder).
2. Add a Kaggle secret `vits_tts_small` holding a Hugging Face token with write access.
3. Enable Internet and a GPU, then run `kaggle_amharic_vits_training.ipynb`.

The model is saved to Hugging Face after every epoch, and training resumes from the last saved epoch.

## Speech

Keep `config.json` (and `speaker_map.json` to use speaker names) next to the model file.

```sh
python infer_amharic.py -m path/to/G_best.pth -s 75 --text "ሰላም"
```
