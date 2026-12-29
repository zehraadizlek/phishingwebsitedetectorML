# Phishing.ML
**Live app:** https://phishingml.streamlit.app/
**Can AI spot a fake website just by looking at it?**

I once nearly got phished by a fake Harvard Review website. That led me to build this project. You upload a screenshot of a website, and the model tells you if it looks like a phishing page.

## How it works

1. The top part of the screenshot is resized to 224x224.
2. A pretrained CLIP model turns it into 512 numbers that describe the image.
3. A logistic regression classifier turns those numbers into a phishing score.

## Results

All 340 test screenshots:

| Model | Phishing caught | Genuine pages flagged | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| MobileNetV2, first version | 36 of 110 | 31 of 230 | 69% | 60% |
| MobileNetV2, fine-tuned | 69 of 110 | 68 of 230 | 68% | 67% |
| CLIP + logistic regression | 93 of 110 | 93 of 230 | 68% | 72% |

I trained the CLIP model again in a new session, which split the images differently. On the same split as the MobileNetV2 models, it caught 91 of 110 phishing pages and flagged 87 of 230 genuine ones.

The dataset is imbalanced, so always answering "genuine" gives 68% accuracy here. That is why I compare the models with balanced accuracy and with the number of phishing pages they catch.

### Cleaner data

303 of the 1,697 screenshots were in groups of near-identical images that had both labels. Many were blank pages or "404 Not Found" errors. The web app uses a CLIP model trained without these groups. On 237 test screenshots with no lookalike in the training data, it caught 55 of 62 phishing pages and flagged 66 of 175 genuine ones. Accuracy was 69% (always answering "genuine" gives 74%) and balanced accuracy was 75%.

## Run it

```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- It is a learning project, not a security tool. It misses some phishing pages and flags many genuine ones.
- It only looks at the design. It does not check the URL, the certificate or the code of the page.
- The dataset is small, and some screenshots show error pages instead of the real website.
- I compared several models on the same test set, so the results may be a little optimistic.

## Data

[Phishing sites screenshot dataset](https://www.kaggle.com/datasets/zackyzac/phishing-sites-screenshot) on Kaggle (MIT license).

## Developed by

Sumeyye Zehra Dizlek
