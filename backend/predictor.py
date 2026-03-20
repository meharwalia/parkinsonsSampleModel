import io
import os
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple

import librosa
import numpy as np
import torch
from addict import Dict
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor

from backend.models.ssl_classification_model import SSLClassificationModel


@dataclass
class PredictionResult:
    probability: float  # probability of Parkinson's (PD)
    prediction: int  # 1 = PD, 0 = Healthy (HC)


class ParkinsonPredictor:
    """
    Thin wrapper around SSL4PR (SSLClassificationModel) to provide a simple
    binary Parkinson's (PD) vs healthy (HC) prediction from raw audio.
    """

    def __init__(
        self,
        device: Optional[str] = None,
        repo_id: str = "morenolq/SSL4PR-wavlm-base-full",
        # Hugging Face repo uses `model_best.pt` for this "full" checkpoint.
        checkpoint_filename: str = "model_best.pt",
        checkpoint_fallback_filenames: Tuple[str, ...] = ("model.pt",),
        max_length_seconds: float = 10.0,
        threshold: float = 0.5,
    ):
        self.threshold = threshold

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # SSL4PR uses this as the audio frontend in its config.
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            "microsoft/wavlm-base-plus",
            do_normalize=False,
        )
        self.sample_rate = int(self.feature_extractor.sampling_rate)
        self.target_num_samples = int(self.sample_rate * max_length_seconds)

        config = self._build_config(num_classes=2)
        self.model = SSLClassificationModel(config=config)

        # Some SSL4PR repos have slightly different checkpoint filenames.
        try:
            ckpt_path = hf_hub_download(repo_id=repo_id, filename=checkpoint_filename)
        except Exception:
            last_err: Optional[Exception] = None
            for alt in checkpoint_fallback_filenames:
                try:
                    ckpt_path = hf_hub_download(repo_id=repo_id, filename=alt)
                    break
                except Exception as e:
                    last_err = e
                    ckpt_path = None  # type: ignore[assignment]
            if ckpt_path is None:
                raise last_err  # type: ignore[misc]
        state_dict = torch.load(ckpt_path, map_location="cpu")
        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

    def _build_config(self, num_classes: int):
        # Mirrors `configs/W_config.yaml` in SSL4PR, but forces binary head.
        cfg = Dict(
            {
                "data": {
                    "ssl": True,
                    "magnitude": False,
                    # Still present to satisfy attribute access in the model class.
                    "stft_params": {"spec_dim": 201},
                },
                "model": {
                    "model_name_or_path": "microsoft/wavlm-base-plus",
                    "num_classes": num_classes,
                    "classifier_type": "attention_pooling",
                    "classifier_num_layers": 2,
                    "classifier_hidden_size": 768,
                    "dropout": 0.1,
                    "freeze_ssl": False,
                    "use_all_layers": True,
                    "frame_fusion": True,
                    "increase_resolution_cnn": False,
                    "classifier_head_type": "linear",
                    "transformer_nhead": 6,
                    "transformer_dim_feedforward": 2048,
                },
            }
        )
        return cfg

    def _decode_audio_to_mono_float32(
        self,
        audio_bytes: bytes,
        extension_hint: str = "wav",
    ) -> np.ndarray:
        """
        Decode uploaded bytes via librosa, resampling to `self.sample_rate`.

        Note: For best results, upload WAV files. Other formats may require
        extra system dependencies for decoding.
        """
        # On Windows, `NamedTemporaryFile(delete=True)` keeps the file handle open,
        # and some decoders (used by librosa) may fail due to file locking.
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=f".{extension_hint}", delete=False) as f:
                tmp_path = f.name
                f.write(audio_bytes)
                f.flush()

            # File is closed here (because the context exited) -> safe for readers.
            audio, _sr = librosa.load(
                tmp_path,
                sr=self.sample_rate,
                mono=True,
            )
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    # Best-effort cleanup; decoding has already happened.
                    pass

        if audio is None or len(audio) == 0:
            raise ValueError("Could not decode audio.")

        # librosa returns float32 by default, but normalize deterministically
        audio = np.asarray(audio, dtype=np.float32)
        max_abs = float(np.max(np.abs(audio)))
        if max_abs > 0:
            audio = audio / max_abs
        return audio

    def _fix_length(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) < self.target_num_samples:
            # Repeat shorter audio to match target length (matches SSL4PR logic).
            n_repeats = int(self.target_num_samples / max(1, len(audio))) + 1
            audio = np.tile(audio, n_repeats)[: self.target_num_samples]
        else:
            # Deterministic inference: take the first N samples.
            audio = audio[: self.target_num_samples]
        return audio

    def predict_from_bytes(self, audio_bytes: bytes, filename: str = "audio.wav") -> PredictionResult:
        ext = (filename.split(".")[-1] or "wav").lower()
        if ext not in {"wav", "wave", "mp3", "m4a", "flac", "ogg", "webm", "aac"}:
            ext = "wav"

        audio = self._decode_audio_to_mono_float32(audio_bytes=audio_bytes, extension_hint=ext)
        audio = self._fix_length(audio)

        features = self.feature_extractor(
            audio,
            sampling_rate=self.sample_rate,
            max_length=self.target_num_samples,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        batch = {"input_values": features.input_values.to(self.device)}

        with torch.inference_mode():
            out = self.model(batch)
            prob = float(out.squeeze().detach().cpu().item())

        pred = 1 if prob >= self.threshold else 0
        return PredictionResult(probability=prob, prediction=pred)

