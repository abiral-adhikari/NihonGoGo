# NihonGoGo

**Japanese manga panels to English · Kathmandu University · COMP 488, Neural Network and Deep Learning**

Upload a panel and compare each Japanese line with its English translation. NihonGoGo finds the dialogue, reads each crop, and places the English text back on the image. The original stays available for comparison.

[Run the app](#run-the-app) · [Model and results](#model-and-results) · [Kaggle notebook](research/notebooks/nihongogo.ipynb) · [Team](#team)

<p align="center">
  <img src="docs/translation.jpg" width="580" alt="The original Japanese panel, English overlay and bilingual transcript in the December 2024 Streamlit demo">
</p>

*Figure 6.2-4 from our GO GO Nihongo report, submitted on 25 December 2024 to Prof. Dr. Bal Krishna Bal, Department of Computer Science and Engineering.*

## Run the app

Use Python 3.11 and a separate virtual environment. The first translation downloads EasyOCR, Manga OCR and Marian weights. Allow several gigabytes for the Python packages and model cache.

```bash
git clone https://github.com/abiral-adhikari/NihonGoGo.git
cd NihonGoGo
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit/app.py
```

Open [localhost:8501](http://localhost:8501). Select **Use the example panel** or upload a JPEG or PNG up to 16 megapixels. Click **Translate panel**. Review the transcript, then download the PNG. A narrow box may be too small for its English translation. In that case the original lettering remains and the transcript shows the complete line.

Run the layout tests without downloading weights with `python -m unittest discover -s streamlit`.

## How a panel becomes a translation

| Stage | What happens |
| --- | --- |
| Locate | EasyOCR finds text regions. [Layout code](streamlit/layout.py) bounds them to the page and removes nested detections. |
| Read | [Manga OCR](https://huggingface.co/kha-white/manga-ocr-base) reads the Japanese text in each crop. |
| Translate | The [Streamlit app](streamlit/app.py) uses pretrained [Helsinki-NLP MarianMT](https://huggingface.co/Helsinki-NLP/opus-mt-ja-en) for Japanese-to-English generation. |
| Render | Pillow fits wrapped lines inside the original boxes. Streamlit displays the result and the bilingual transcript. |

## Model and results

Our research question was how well a recurrent model with attention could translate short Japanese sentences. The team trained a separate TensorFlow model on parallel Japanese and English sentences. The demo uses pretrained Marian weights, so its image translations and the research measurements come from different models.

| Reported experiment | December 2024 result |
| --- | --- |
| Mean sentence BLEU | **0.52** on 1,000 randomly sampled test pairs, measured with NLTK on a 0–1 scale |
| Training | Kaggle P100, batch size 64, Adam at 0.001, up to 20 epochs |
| Limitation | Longer sentences were harder to translate. OCR errors and speech-bubble placement were outside this text-only evaluation. |

The training pipeline normalizes punctuation and character width, tokenizes Japanese with Janome and English with Keras, and adds start and end markers. Two stacked LSTMs encode the source. Two decoder LSTMs query the encoder states through scaled dot-product attention. A vocabulary projection predicts the next English token. The loss ignores padding.

<details>
<summary>See the team’s network diagram, loss curve and BLEU plot</summary>

![LSTM encoder and decoder joined by query, key and value attention](docs/architecture.png)
![Training and validation loss from the report](docs/loss.png)
![Reported BLEU progression](docs/bleu.png)

</details>

## Explore the research

| Path | Contents |
| --- | --- |
| [Raw corpus](data/jpn-eng) | 109,964 parallel pairs. Each line keeps the original source attribution. |
| [Processed corpus](data/processed_data.csv) | 109,779 rows with segmented sentences, boundary markers and lengths. |
| [Abiral’s Kaggle experiment](research/notebooks/nihongogo.ipynb) | Earlier additive attention model, including a 1,000-pair development subset. The original notebook reads `jpn.txt` from `/kaggle/input/jpn-eng`. |
| [Team training notebook](research/notebooks/translation-ja-to-en-aniki-data.ipynb) | Stacked LSTMs, scaled attention, checkpointing, BLEU and export. |
| [OCR experiments](research/ocr) · [Early experiments](research/experiments) | Recognition and translation prototypes, including alternative directions and model families. |

For the team experiment, attach [the notebook data directory](research/notebooks/datas) as a folder named `datas` under `/kaggle/input/go-go-nihongo/`. Open the training notebook with `kaggle=1` and `collab=0`. Use a GPU for the full run. The notebook writes checkpoints, tokenizer files, `encoder_model.keras` and `decoder_model.keras` under `/kaggle/working/`. Save these together before ending the session. The historic notebooks retain their platform-specific paths and exploratory cells. The app runs independently of those exports.

The [corpus notice](data/jpn-eng/_about.txt) credits [ManyThings](https://www.manythings.org/anki/) and [Tatoeba](https://tatoeba.org/) under [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/). Keep the attribution when reusing the processed data.

## Team

The [milestone report](docs/milestone.pdf), chapter 4, records the division of work. The original [team repository](https://github.com/Eemayas/GO_GO_Nihongo) and this repository share the project history.

| Contributor | Work |
| --- | --- |
| [Abiral Adhikari](https://github.com/abiral-adhikari) | Parallel corpus, processed sentence pairs, English and Japanese tokenizers, Kaggle experiments and joint model development. |
| [Jayash Bhattarai](https://github.com/JayashBhattarai) | Preprocessing and Japanese tokenization experiments, project documentation. |
| [Prashant Manandhar](https://github.com/Eemayas) | Joint model development and training, OCR integration and Streamlit application. |
| [Hridaya Pradhan](https://github.com/Re-Dei) | Manga OCR experiments, text extraction and the image replacement workflow. |

The repositories record work from October 2024 through January 2025. The [course syllabus](https://www.studocu.com/row/document/kathmandu-university/neural-networks-and-deep-learning/comp-488-neural-network-deep-learning-syllabus/113399613) and the December report identify the course and its academic context.
