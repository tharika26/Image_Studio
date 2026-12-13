# Image Studio

Six image tools in one app, running on pretrained models (CPU-friendly):
text to image, sketch to image, style transfer, inpainting, outpainting, colorization.

## Run (Windows PowerShell)
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install -r requirements.txt
    uvicorn backend.app:app
Open http://localhost:8000. Each tool downloads its model on first use.

Models: stabilityai/sd-turbo, stable-diffusion-v1-5/stable-diffusion-inpainting, Zhang et al. colorization (OpenCV DNN).
Note: SD-Turbo is non-commercial unless you hold a Stability AI license.
