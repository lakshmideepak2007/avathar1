# AI Avatar Creator — Streamlit Capstone

A Streamlit app that uses a real Diffusers image-to-image model (DreamShaper 8) to transform an uploaded photograph into a selected artistic style.

## Features
- Photo upload and preview
- Five styles: 3D Cartoon, Anime, Digital Art, Professional, Fantasy
- Adjustable transformation strength, steps, and seed
- Original/result comparison
- PNG download
- SQLite-backed recent avatar history
- Graceful error display (no filter-based placeholder is substituted)

## Run locally
Use Python 3.11 and a machine with enough memory. CPU inference can be slow and memory-intensive.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The first generation downloads the model and can take several minutes.

## Deploy to Streamlit Community Cloud
1. Upload these files to the root of your GitHub repository.
2. In Streamlit Community Cloud, select `streamlit_app.py` as the main file.
3. Keep `requirements.txt` in the same root directory.
4. Set the Python version to 3.11 if the platform offers runtime selection.
5. Commit and push changes, then reboot the app and inspect logs if the build fails.

## Important hosting note
Local Stable Diffusion needs substantial RAM/CPU or a compatible GPU. Free Streamlit hosting may not have enough resources to run the model reliably. If you see out-of-memory errors or very slow generation, deploy the model to a GPU-backed inference service and call it from this Streamlit UI.

SQLite saves history on the server filesystem. Some hosted environments use ephemeral storage, so history may be cleared after rebuilds or restarts. For permanent multi-user history, connect a persistent database and object storage (for example, Supabase).

## Model
Default model: `Lykon/dreamshaper-8`. Set `AVATAR_MODEL_ID` as an environment variable to select a compatible Diffusers image-to-image model.
