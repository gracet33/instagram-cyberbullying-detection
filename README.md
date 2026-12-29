# Detecting Cyberbullying in Instagram Comments

**Most cyberbullying detectors are built on Twitter data. Instagram talks differently: its own hashtags, slang, @mentions and emojis. Can a model built for Instagram catch cyberbullying better?**

My Master of Data Science research project (Universiti Malaya).

📓 **Full analysis:** [`instagram_cyberbullying_research.ipynb`](instagram_cyberbullying_research.ipynb), with code, charts and results for every model. The printed data tables are left out to protect the Instagram users in the dataset.

## What I did
1. **Data:** the BullyBlocker Instagram dataset (Hamlett et al., 2022; 1,065 bullying and 7,389 non-bullying comments), plus 14,766 recent comments I scraped from 31 Instagram accounts (influencers, celebrities, politicians and news outlets)
2. **Instagram-aware clean-up:** kept @mentions as a special token, turned emojis into words, removed links and handled Instagram hashtags and slang; balanced the classes to 3 non-bullying comments per bullying one
3. **Extra signals:** labelled each comment's **sentiment** (RoBERTa) and strongest **emotion** (DistilRoBERTa), after comparing them with the older VADER and NRC word-list tools
4. **Models:** SVM and LightGBM (TF-IDF features, tuned with 5-fold cross-validated grid search) and a fine-tuned **BERT** model, each in three versions: text only, text + sentiment, and text + sentiment + emotion
5. **Real-world check:** hand-labelled 160 of the fresh comments and tested the model on them
6. **Demo:** a comment-filtering Streamlit app: type a comment and it is flagged if the model scores it above 0.5 ([`main.py`](main.py)). It uses the BERT version with sentiment and emotion, which catches the most bullying (86%)

## Results

| Model | Accuracy | F1 (bullying) | Precision (bullying) | Recall (bullying) |
|---|---|---|---|---|
| SVM, text only | 86% | 0.68 | 0.80 | 0.59 |
| SVM, text + sentiment + emotion | 88% | 0.75 | 0.81 | 0.70 |
| LightGBM, text only | 83% | 0.64 | 0.70 | 0.59 |
| LightGBM, text + sentiment + emotion | 88% | 0.75 | 0.76 | 0.74 |
| BERT, text only | 89% | 0.75 | 0.77 | 0.74 |
| **BERT, text + sentiment** | **90%** | **0.78** | 0.75 | **0.82** |
| BERT, text + sentiment + emotion | 86% | 0.74 | 0.65 | 0.86 |

- **BERT did best**, even on a fairly small dataset: 90% accuracy, an average F1 of 0.86, and 82% of bullying comments caught.
- **Adding sentiment helped every model.** Adding emotion helped SVM and LightGBM, but made BERT flag too many harmless comments (recall up, precision down).
- **On fresh Instagram comments** the model scored 85% accuracy and 0.89 precision. It missed some bullying written only in emojis or new slang (like "kys"), which the older training data lacks.
- The modern transformer tools labelled sentiment and emotion better than the older word-list tools.

## Run the app
```bash
pip install -r requirements.txt
pip install streamlit
streamlit run main.py
```
The fine-tuned BERT weights are in [`final_final/`](final_final) (stored with Git LFS).

## Tools
Python · TensorFlow · Hugging Face Transformers (BERT, RoBERTa, DistilRoBERTa) · scikit-learn · LightGBM · NLTK · pandas · Streamlit · Google Colab

## Data
M. Hamlett, G. Powell, Y. N. Silva, D. L. Hall. *A Labeled Dataset for Investigating Cyberbullying Content Patterns in Instagram.* ICWSM 2022.
