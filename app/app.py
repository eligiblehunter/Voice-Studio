"""Gradio user interface for Temanggung Voice Studio."""
import gradio as gr
from tts_engine import synthesize

def generate(text, mode, description, reference_audio, seed):
    try:
        path = synthesize(text, mode, description, reference_audio, int(seed))
        return path, "Audio berhasil dibuat."
    except Exception as exc:
        return None, f"Gagal: {exc}"

with gr.Blocks(title="Temanggung Voice Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Temanggung Voice Studio\nOpen-source multilingual AI voice studio.")
    text = gr.Textbox(label="Teks narasi", lines=6, placeholder="Masukkan naskah bahasa Indonesia...")
    mode = gr.Radio(choices=[("Text-to-Speech", "tts"), ("Voice Design", "design"), ("Voice Cloning", "clone")], value="tts", label="Mode")
    description = gr.Textbox(label="Deskripsi suara", placeholder="Pria dewasa, hangat, artikulasi jelas, gaya storyteller...")
    reference = gr.Audio(label="Sampel suara untuk cloning (gunakan suara sendiri atau yang diizinkan)", type="filepath")
    seed = gr.Number(label="Seed", value=42, precision=0)
    button = gr.Button("Buat suara", variant="primary")
    status = gr.Textbox(label="Status", interactive=False)
    audio = gr.Audio(label="Hasil audio", type="filepath")
    button.click(generate, [text, mode, description, reference, seed], [audio, status])

if __name__ == "__main__":
    demo.queue().launch()
