import io
import sys
import numpy as np
from PIL import Image, ImageFilter
import gradio as gr

# ── lazy-loaded model handles ──────────────────────────────────────────────────
_clipseg_proc = None
_clipseg_model = None
_rembg_session = None


def _get_clipseg():
    global _clipseg_proc, _clipseg_model
    if _clipseg_proc is None:
        from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation
        print("Loading CLIPSeg model…", flush=True)
        _clipseg_proc = CLIPSegProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
        _clipseg_model = CLIPSegForImageSegmentation.from_pretrained(
            "CIDAS/clipseg-rd64-refined"
        )
        _clipseg_model.eval()
        print("CLIPSeg ready.", flush=True)
    return _clipseg_proc, _clipseg_model


def _get_rembg():
    global _rembg_session
    if _rembg_session is None:
        from rembg import new_session
        print("Loading rembg model…", flush=True)
        _rembg_session = new_session("u2net")
        print("rembg ready.", flush=True)
    return _rembg_session


# ── core logic ─────────────────────────────────────────────────────────────────

def _remove_bg_auto(image: Image.Image) -> Image.Image:
    """Remove background automatically using rembg (U2Net)."""
    from rembg import remove
    session = _get_rembg()
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    result_bytes = remove(buf.getvalue(), session=session)
    return Image.open(io.BytesIO(result_bytes)).convert("RGBA")


def _remove_bg_subject(image: Image.Image, subject: str) -> Image.Image:
    """
    Use CLIPSeg to isolate a user-specified subject and make everything
    else transparent.
    """
    import torch

    proc, model = _get_clipseg()
    w, h = image.size
    rgb = image.convert("RGB")

    inputs = proc(
        text=[subject],
        images=[rgb],
        padding=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**inputs)

    # logits shape: (1, H, W) → squeeze to (H, W)
    logits = outputs.logits
    if logits.dim() == 3:
        logits = logits[0]

    prob = torch.sigmoid(logits).cpu().numpy()  # values in [0, 1]

    # Resize heatmap to original resolution
    mask_img = Image.fromarray((prob * 255).astype(np.uint8), mode="L")
    mask_img = mask_img.resize((w, h), Image.BILINEAR)

    # Smooth to reduce hard pixelation
    mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=3))
    mask_arr = np.array(mask_img, dtype=np.float32)

    # Stretch contrast so the brightest region becomes fully opaque
    max_val = mask_arr.max()
    if max_val < 1e-6:
        # Model found nothing — fall back to rembg
        return _remove_bg_auto(image)

    normalized = mask_arr / max_val
    threshold = 0.30
    alpha = np.clip((normalized - threshold) / (1.0 - threshold), 0.0, 1.0)
    alpha = (alpha * 255).astype(np.uint8)

    rgba = image.convert("RGBA")
    r, g, b, _ = rgba.split()
    alpha_ch = Image.fromarray(alpha, mode="L")
    return Image.merge("RGBA", (r, g, b, alpha_ch))


def _apply_background(img_rgba: Image.Image, mode: str) -> Image.Image:
    if mode == "White":
        bg = Image.new("RGBA", img_rgba.size, (255, 255, 255, 255))
        bg.paste(img_rgba, mask=img_rgba.split()[3])
        return bg.convert("RGB")
    # Transparent — keep RGBA so Gradio saves as PNG
    return img_rgba


# ── Gradio handler ─────────────────────────────────────────────────────────────

def process(image, subject: str, bg_mode: str):
    if image is None:
        return None, "⚠ Please upload an image first."

    # Accept both numpy (from gr.Image) and PIL
    pil = (
        Image.fromarray(image).convert("RGB")
        if isinstance(image, np.ndarray)
        else image.convert("RGB")
    )

    try:
        subject = subject.strip() if subject else ""
        if subject:
            result_rgba = _remove_bg_subject(pil, subject)
        else:
            result_rgba = _remove_bg_auto(pil)

        result = _apply_background(result_rgba, bg_mode)
        note = (
            "✓ Done! Transparent PNG — right-click the result image to save."
            if bg_mode == "Transparent"
            else "✓ Done!"
        )
        return result, note
    except Exception as exc:
        return None, f"Error: {exc}"


# ── UI ─────────────────────────────────────────────────────────────────────────

CSS = """
#title { text-align: center; margin-bottom: 0.25rem; }
#subtitle { text-align: center; color: #666; margin-bottom: 1rem; }
.panel { border: 1px solid #e0e0e0; border-radius: 12px; padding: 1rem; }
"""

with gr.Blocks(title="Background Remover", css=CSS) as demo:
    gr.Markdown("# Background Remover", elem_id="title")
    gr.Markdown(
        "Upload an image, optionally describe the subject to keep, "
        "then choose your background style.",
        elem_id="subtitle",
    )

    with gr.Row():
        # ── Left: inputs ──────────────────────────────────────────────────────
        with gr.Column(scale=1, elem_classes="panel"):
            input_image = gr.Image(
                label="Upload Image",
                type="numpy",
                height=340,
            )

            subject_input = gr.Textbox(
                label="Subject to keep (optional)",
                placeholder="e.g. person, cat, car, red bag …",
                info=(
                    "Leave blank to auto-detect the main subject. "
                    "Enter a word or phrase to target a specific object."
                ),
            )

            bg_choice = gr.Radio(
                choices=["Transparent", "White"],
                value="Transparent",
                label="Background",
            )

            with gr.Row():
                clear_btn = gr.ClearButton(
                    components=[input_image, subject_input],
                    value="Clear",
                )
                run_btn = gr.Button("Remove Background", variant="primary")

            status_box = gr.Textbox(
                label="Status",
                interactive=False,
                show_label=False,
                container=False,
            )

        # ── Right: output ─────────────────────────────────────────────────────
        with gr.Column(scale=1, elem_classes="panel"):
            output_image = gr.Image(
                label="Result",
                type="pil",
                height=340,
                interactive=False,
            )

    # ── examples ──────────────────────────────────────────────────────────────
    gr.Examples(
        examples=[
            [None, "",        "Transparent"],
            [None, "person",  "White"],
            [None, "cat",     "Transparent"],
            [None, "car",     "White"],
        ],
        inputs=[input_image, subject_input, bg_choice],
        label="Example prompts (upload your own image first)",
    )

    run_btn.click(
        fn=process,
        inputs=[input_image, subject_input, bg_choice],
        outputs=[output_image, status_box],
    )

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv)
