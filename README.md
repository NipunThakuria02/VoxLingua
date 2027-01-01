# VoxLingua

VoxLingua is a local web app that listens to a short speech recording and answers three questions:

1. Which language is being spoken?
2. Is there a problem with the recording, such as noise or clipping?
3. What does the sound look like when you measure it?

You can upload a WAV file or record in the browser. Recordings must be 1 to 15 seconds long. All analysis runs on your own computer, and your audio is not uploaded anywhere.

![VoxLingua home page](docs/images/homepage.jpg)

## What is in the app

| Page | What it does |
| --- | --- |
| Language Lab | Names the language, shows the top five scores and marks a typical region for that language on a globe |
| Voice Lab | Shows the waveform, spectrogram, pitch and loudness, and names the most likely recording problem |
| Research Lab | Compares the recording-problem models on test data |
| Methodology | Explains how each part works |

Both labs share the same recording, so you only need to record or upload once.

## Setup

You need Windows, Python 3.11 or 3.12, and about 13 GB of free disk space. The language models take up 4.86 GB, but the downloader checks for extra room first. An NVIDIA graphics card makes language detection much faster, but it is not required.

Run these commands from the project folder.

**1. Install the packages**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
python -m pip install -e .
```

Without an NVIDIA card, use `requirements-cpu.txt` and `https://download.pytorch.org/whl/cpu` in the third command.

**2. Download the language models (4.86 GB)**

```powershell
python scripts/setup_local.py
python -m ml.download_models --destination models/upstream --approved
```

**3. Turn on language detection**

```powershell
python scripts/setup_local.py --upstream models/upstream
```

Language detection stays off until you do this step.

**4. Add the recording-problem models (optional)**

These are in a separate file, `VoxLingua-Runtime-Models.zip`, which is not in this repository. If you have it, run:

```powershell
python scripts/setup_local.py --bundle PATH\TO\VoxLingua-Runtime-Models.zip
```

Without it, the rest of the app still works, but Voice Lab cannot name the recording problem and Research Lab has no results to show.

**5. Start the app**

```powershell
python -m streamlit run app.py
```

Open http://127.0.0.1:8501. The first analysis can take a minute or more while the models load.

## Recording your voice

1. Open Language Lab and choose **Add audio**, then **Record (experimental)**.
2. Select **Record audio** and allow the microphone.
3. Speak for about 10 seconds. Short clips give worse results.
4. Stop the recording, then select **Analyse audio**.

## How it works

```mermaid
flowchart LR
    A[Upload or record] --> B[Check the audio]
    B --> C[Language detection]
    B --> D[Recording-problem detection]
    B --> E[Sound measurements]
    C --> F[Results]
    D --> F
    E --> F
```

The three parts run separately. If one fails, the others still show their results.

### Language detection

1. **Vaani-LID**, a pretrained model from ARTPARK-IISc, scores 42 languages and dialects.
2. If its top score is below 0.50, a layer retrained for this project can choose one of 14 major languages instead.
3. If that layer does not decide, **Whisper large-v3-turbo** from OpenAI can settle some mix-ups involving Hindi or Tamil.

The app always shows Vaani's original scores, even when a later step changes the answer.

The 14 languages are Assamese, Bengali, English, Gujarati, Hindi, Kannada, Malayalam, Marathi, Nepali, Odia, Punjabi, Tamil, Telugu and Urdu. The layer was trained on clean speech and on copies with added echo and background noise, so that it copes better with microphone recordings.

### Recording-problem detection

The app calculates 84 numbers that describe the sound and passes them to four models: a decision tree, Random Forest, AdaBoost and XGBoost. A logistic regression model combines their answers into one of six results:

- reference (no problem found)
- added noise
- clipping
- low volume
- frequency filtering
- interruption

### Sound measurements

Voice Lab measures loudness, clipping, estimated signal-to-noise ratio, speech activity, silence and pitch. These come from signal processing and do not use the trained models.

## Results

### Language detection

Tested on 240 FLEURS recordings that were not used for training. The microphone rows use simulated echo and noise.

| Input | Before retraining | After retraining |
| --- | --- | --- |
| Original WAV | 171 correct (71%) | 189 correct (79%) |
| Simulated microphone, 10 seconds | 137 correct (57%) | 162 correct (68%) |
| Simulated microphone, 5 seconds | 121 correct (50%) | 141 correct (59%) |

### Recording-problem detection

Tested on 246 samples made from 41 recordings. The problems were added by software.

| Method | Accuracy |
| --- | --- |
| XGBoost | 91.5% |
| Average of the four models | 91.5% |
| Random Forest | 90.2% |
| Combined model used by the app | 89.4% |
| Decision tree | 85.8% |
| AdaBoost | 80.1% |
| Simple threshold rules | 41.5% |

The combined model was chosen before testing, so the app uses it even though XGBoost scored slightly higher.

## Known limits

- Accuracy has not been measured with real microphones.
- Urdu is usually mistaken for another language. Only 3 of 20 were correct in the 10-second test. Odia is also weak, with 8 of 20.
- Smaller languages such as Bhojpuri and Maithili may be labelled as one of the 14 major languages. In a check that left each major language out of training in turn, correct answers for the missing language fell from 62% to 53%.
- The app always picks one of its 42 labels, even if the language is not one of them. It does not handle two languages mixed in one recording.
- The globe shows where a language is commonly spoken. It does not show where the speaker is from.
- Some Windows security policies block XGBoost's `xgboost.dll`. When that happens, recording-problem detection does not work.

## Retraining the language layer

Each training folder must be arranged as `<language code>/<train or test>/*.wav`, for example `hi_in/train/clip.wav`. Every language in the script needs training clips.

This command downloads about 600 MB of speech for nine of the languages:

```powershell
python -m ml.download_language_speech --destination data/language
```

The other five languages come from the project's main speech dataset, described in [data/README.md](data/README.md). Then run:

```powershell
python -m ml.train_language_head --speech data/raw/production/speech data/language/speech --noise data/raw/production/noise
```

The script prints the results before and after training, then saves the new layer to `src/voxlingua/language_head.npz`. The published results also used the speech from the project's small pilot dataset.

## Project layout

| Path | Contents |
| --- | --- |
| `app.py` | The Streamlit app |
| `frontend/ui/` | Charts, styling, the recorder and other interface parts |
| `src/voxlingua/` | Audio checks, language detection, sound measurements and model loading |
| `ml/` | Data download, training and evaluation scripts |
| `scripts/setup_local.py` | Links the models to the app |
| `configs/` | App settings |
| `tests/` | Automated tests |

Run the tests with:

```powershell
python -m pytest
```

## Data and credits

| Source | Used for | License |
| --- | --- | --- |
| [Vaani-LID](https://huggingface.co/ARTPARK-IISc/Vaani-LID_v0) by ARTPARK-IISc | Language detection | MIT |
| [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) by OpenAI | Second check for language detection | MIT |
| [Google FLEURS](https://huggingface.co/datasets/google/fleurs) | Speech for training and testing | CC BY 4.0 |
| [MUSAN](https://www.openslr.org/17/) | Background noise | CC BY 4.0 |
| [ESC-10](https://github.com/karolpiczak/ESC-50) | Background noise in the pilot | CC BY 3.0 |
