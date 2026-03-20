# Parkinson's Binary Detector (Demo)

This is a very small website that:
1. Lets you upload an audio file, or record audio in the browser
2. Runs a pretrained speech model to predict **PD (Parkinson's) vs HC (Healthy)**
3. Displays the binary result

Notes:
- This is a demo UI, not a medical device.
- WAV audio works best for uploads and recordings.

## Run (local)

1. Create a Python venv and install dependencies:

```powershell
cd "c:\Users\mehar\OneDrive\Desktop\Parkinsons sample model"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

2. Start the server:

```powershell
python server.py
```

3. Open:
`http://localhost:8000`

## How prediction works

The backend loads the pretrained **SSL4PR WavLM Base (full)** checkpoint from Hugging Face and runs it on a 10-second window of your audio. Threshold is `0.5`:
- `>= 0.5` => `PD`
- `< 0.5` => `HC`

