"""VoxCPM2 inference adapter for Temanggung Voice Studio."""
from pathlib import Path
from typing import Optional
import os
import soundfile as sf
from voxcpm import VoxCPM

MODEL_ID = os.getenv("VOXCPM_MODEL_ID", "openbmb/VoxCPM2")
OUTPUT_DIR = Path(os.getenv("VOICE_STUDIO_OUTPUT_DIR", "outputs"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
_model = None

def get_model():
    global _model
    if _model is None:
        _model = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False)
    return _model

def synthesize(text: str, mode: str = "tts", voice_description: str = "", reference_audio: Optional[str] = None, seed: int = 42) -> str:
    text = (text or "").strip()
    if not text:
        raise ValueError("Masukkan teks narasi terlebih dahulu.")
    if mode not in {"tts", "design", "clone"}:
        raise ValueError("Mode tidak dikenal.")
    prompt = text
    if mode == "design":
        description = (voice_description or "").strip()
        if not description:
            raise ValueError("Isi deskripsi suara untuk Voice Design.")
        prompt = f"({description}){text}"
    kwargs = {"text": prompt, "cfg_value": 2.0, "inference_timesteps": 10, "seed": int(seed)}
    if mode == "clone":
        if not reference_audio or not Path(reference_audio).is_file():
            raise ValueError("Unggah file sampel suara yang valid.")
        # VoxCPM2 model card uses prompt_wav_path for reference-voice conditioning.
        kwargs["reference_wav_path"] = reference_audio
    model = get_model()
    wav = model.generate(**kwargs)
    output = OUTPUT_DIR / "voice_studio_output.wav"
    sf.write(str(output), wav, model.tts_model.sample_rate)
    return str(output)
