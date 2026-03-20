import asyncio
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware

from backend.predictor import ParkinsonPredictor


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Parkinson's Speech Binary Detector")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.on_event("startup")
async def _startup():
    # Model download + load can take time; do it once at startup.
    app.state.predictor = ParkinsonPredictor()


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    try:
        audio_bytes = await file.read()
        if not audio_bytes:
            return JSONResponse({"error": "Empty audio file."}, status_code=400)

        filename = file.filename or "audio.wav"
        predictor: ParkinsonPredictor = app.state.predictor

        result = predictor.predict_from_bytes(audio_bytes, filename=filename)

        # Class mapping (SSL4PR): 1=PD, 0=HC
        return {
            "parkinsons_prob": result.probability,  # probability of PD
            "prediction": "PD" if result.prediction == 1 else "HC",
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="localhost", port=8000, reload=False)

