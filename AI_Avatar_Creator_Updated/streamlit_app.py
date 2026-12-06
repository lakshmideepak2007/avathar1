import io
import os
import sqlite3
from datetime import datetime
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageOps, ImageStat
from diffusers import StableDiffusionImg2ImgPipeline

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "avatar_history.db"
MODEL_ID = os.getenv("AVATAR_MODEL_ID", "Lykon/dreamshaper-8")
MAX_HISTORY = 12

st.set_page_config(
    page_title="Avatar Creator AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp {background:linear-gradient(135deg,#faf7ff 0%,#f2edff 48%,#fff8ff 100%);font-family:Inter,sans-serif;color:#24163f}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#f0e9ff,#faf7ff);border-right:1px solid #e3d7fb}
.main .block-container {max-width:1250px;padding-top:1.6rem;padding-bottom:3rem}
.hero {background:linear-gradient(120deg,#2e1065,#6d28d9 52%,#a855f7);padding:34px;border-radius:24px;color:white;margin-bottom:24px;box-shadow:0 16px 38px #5b21b633}
.hero h1 {color:white!important;font-size:clamp(28px,4vw,40px);font-weight:800;margin:0 0 10px}
.hero p {color:#ede9fe!important;font-size:16px;line-height:1.7;margin:0}
.section-title {color:#3b176e;font-size:21px;font-weight:800;margin:5px 0 14px}
.feature-card,.info-card {background:white;border:1px solid #e7defa;border-radius:17px;padding:17px;min-height:100px}
.feature-icon {font-size:25px;margin-bottom:6px}.feature-title{font-weight:800;color:#4c1d95}.feature-description{color:#786b91;font-size:12px;margin-top:5px}
h1,h2,h3,h4 {color:#3b176e!important}
.stButton>button {background:linear-gradient(100deg,#6d28d9,#9333ea);color:white!important;border:0;border-radius:12px;min-height:46px;font-weight:700}
.stDownloadButton>button {background:#f3e8ff;color:#6b21a8!important;border:1px solid #d8b4fe;border-radius:12px;min-height:44px;font-weight:700}
[data-testid="stFileUploader"]{background:#faf7ff;border:1.5px dashed #b69ae9;border-radius:15px;padding:10px}
[data-testid="stImage"] img{border-radius:15px}
.small-note{color:#7c6b94;font-size:12px;line-height:1.6}
.footer{text-align:center;color:#897b9f;font-size:12px;padding:28px 0 8px}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🎨 Avatar Creator AI</h1>
  <p>Transform your photo into a creative avatar using a real image-to-image AI model.
  Choose a style, compare the result, download it, and revisit saved creations.</p>
</div>
""", unsafe_allow_html=True)

STYLE_PROMPTS = {
    "3D Cartoon": "polished 3D cartoon character portrait, expressive eyes, detailed 3D render, soft cinematic lighting, vibrant colors",
    "Anime": "beautiful anime portrait illustration, clean line art, expressive eyes, detailed cel shading, vibrant colors",
    "Digital Art": "high quality digital art portrait, professional digital painting, refined colors, beautiful lighting",
    "Professional": "professional studio headshot portrait, natural facial proportions, elegant modern portrait photography, soft studio lighting, clean background",
    "Fantasy": "fantasy character portrait, magical atmosphere, luminous details, cinematic lighting, intricate fantasy digital painting",
}

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS avatars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created TEXT NOT NULL,
                style TEXT NOT NULL,
                prompt TEXT NOT NULL,
                image_png BLOB NOT NULL
            )
        """)
        conn.commit()

def save_history(image_bytes, style, prompt):
    created = datetime.now().strftime("%d %b %Y, %I:%M %p")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO avatars(created, style, prompt, image_png) VALUES (?, ?, ?, ?)",
            (created, style, prompt, sqlite3.Binary(image_bytes)),
        )
        conn.execute(
            "DELETE FROM avatars WHERE id NOT IN (SELECT id FROM avatars ORDER BY id DESC LIMIT ?)",
            (MAX_HISTORY,),
        )
        conn.commit()

def read_history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, created, style, prompt, image_png FROM avatars ORDER BY id DESC LIMIT ?",
            (MAX_HISTORY,),
        ).fetchall()
    return [dict(row) for row in rows]

@st.cache_resource(show_spinner=False)
def load_model():
    # Stable Diffusion 1.5-family image-to-image pipeline.
    # CPU mode is memory-intensive and may be too slow for free cloud hosting.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=dtype,
        use_safetensors=True,
    )
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if device == "cuda":
        try:
            pipe.vae.config.force_upcast = True
        except Exception:
            pass
    return pipe, device

def image_to_png_bytes(image):
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", optimize=True)
    return buf.getvalue()

init_db()

if "generated_png" not in st.session_state:
    st.session_state.generated_png = None
if "original_png" not in st.session_state:
    st.session_state.original_png = None
if "generated_style" not in st.session_state:
    st.session_state.generated_style = ""

with st.sidebar:
    st.markdown("## ✨ Creative Studio")
    st.caption("Your personal AI avatar workspace")
    st.markdown("---")
    st.markdown("### 🪄 How it works")
    st.markdown("1. Upload a clear photo\n\n2. Choose a style\n\n3. Adjust transformation strength\n\n4. Generate with the AI model\n\n5. Compare and download")
    st.markdown("---")
    st.markdown("### 🎨 Available styles")
    for style in STYLE_PROMPTS:
        st.write(f"• {style}")
    st.markdown("---")
    st.caption(f"Model: {MODEL_ID}")
    st.caption("The first generation downloads model files and may take several minutes.")

feature_cols = st.columns(3)
for col, icon, title, desc in zip(
    feature_cols,
    ["📸", "✨", "⬇️"],
    ["Upload a Photo", "Real AI Transformation", "Download PNG"],
    ["Start with a portrait you choose.", "Generate a new stylized image with Diffusers.", "Save the result in high-quality PNG format."],
):
    with col:
        st.markdown(
            f'<div class="feature-card"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-description">{desc}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("---")
left, right = st.columns([1, 1], gap="large")

with left:
    st.markdown('<div class="section-title">📤 Upload Your Photo</div>', unsafe_allow_html=True)
    uploaded = st.file_uploader(
        "Choose a portrait image",
        type=["png", "jpg", "jpeg", "webp"],
        help="A clear, front-facing photo usually gives better results.",
    )
    original = None
    if uploaded is not None:
        try:
            original = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
            if original.width * original.height > 16_000_000:
                original.thumbnail((3000, 3000))
            st.session_state.original_png = image_to_png_bytes(original)
            st.image(original, caption=f"Original photo · {original.width} × {original.height}", use_container_width=True)
        except Exception as exc:
            st.error(f"Could not read this image: {exc}")

with right:
    st.markdown('<div class="section-title">🎨 Customize Your Avatar</div>', unsafe_allow_html=True)
    selected_style = st.selectbox("Choose an avatar style", list(STYLE_PROMPTS.keys()))
    extra_details = st.text_area(
        "Optional details",
        placeholder="Example: lavender background, smiling, soft lighting...",
        max_chars=250,
        height=90,
    )
    strength = st.slider(
        "Artistic transformation",
        min_value=0.25,
        max_value=0.85,
        value=0.55,
        step=0.05,
        help="Lower values preserve more of the source image; higher values transform it more strongly.",
    )
    steps = st.slider("Generation steps", min_value=15, max_value=35, value=25, step=5)
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=42, step=1)
    generate = st.button("✨ Generate My AI Avatar", type="primary", use_container_width=True)

if generate:
    if original is None:
        st.warning("Upload a photo before generating an avatar.")
    else:
        st.session_state.generated_png = None
        prompt = (
            STYLE_PROMPTS[selected_style]
            + ", centered head-and-shoulders portrait, preserve recognizable facial features, "
              "natural facial proportions, detailed face, clean composition, high quality"
        )
        if extra_details.strip():
            prompt += ", " + extra_details.strip()
        negative_prompt = (
            "blurry, low quality, distorted face, malformed eyes, deformed features, "
            "duplicate face, text, watermark, cropped head, oversaturated"
        )
        try:
            with st.spinner("Loading the AI model and generating your avatar. First run may take several minutes..."):
                pipe, device = load_model()
                # A square 512px input is more suitable for the model than the earlier 384px input.
                model_image = ImageOps.fit(
                    original,
                    (512, 512),
                    method=Image.Resampling.LANCZOS,
                )
                generator = torch.Generator(device=device).manual_seed(int(seed))
                with torch.inference_mode():
                    result = pipe(
                        prompt=prompt,
                        negative_prompt=negative_prompt,
                        image=model_image,
                        strength=float(strength),
                        guidance_scale=6.5,
                        num_inference_steps=int(steps),
                        generator=generator,
                    )
                if not result.images:
                    raise RuntimeError("The model did not return an image.")
                avatar = result.images[0].convert("RGB")
                brightness = sum(ImageStat.Stat(avatar.convert("L")).mean) / 1
                if brightness < 3:
                    raise RuntimeError(
                        "The generated image is almost completely black. "
                        "This is usually a model/runtime issue, not a valid avatar. "
                        "Check the Streamlit logs and installed Torch/Diffusers versions."
                    )
                png_bytes = image_to_png_bytes(avatar)
                save_history(png_bytes, selected_style, prompt)
                st.session_state.generated_png = png_bytes
                st.session_state.generated_style = selected_style
                st.success("Your AI avatar has been generated and saved to history.")
        except Exception as exc:
            st.error("Avatar generation failed. No filter-based placeholder was substituted.")
            st.exception(exc)
            st.info(
                "If deployment runs out of memory, use a GPU-backed host or a hosted image-generation inference API. "
                "Free Streamlit hosting may not have enough memory for local Stable Diffusion."
            )

if st.session_state.generated_png:
    st.markdown("---")
    st.markdown('<div class="section-title">💜 Compare Your Result</div>', unsafe_allow_html=True)
    before, after = st.columns(2, gap="large")
    with before:
        st.markdown("#### 📷 Original Photo")
        if st.session_state.original_png:
            st.image(st.session_state.original_png, use_container_width=True)
    with after:
        st.markdown(f"#### ✨ {st.session_state.generated_style}")
        st.image(st.session_state.generated_png, use_container_width=True)
        st.download_button(
            "⬇️ Download Avatar (PNG)",
            data=st.session_state.generated_png,
            file_name="my_ai_avatar.png",
            mime="image/png",
            use_container_width=True,
        )

st.markdown("---")
st.markdown('<div class="section-title">🕘 Saved Avatar History</div>', unsafe_allow_html=True)
st.caption("The app stores recent generated PNGs in a local SQLite database. On hosted services with ephemeral filesystems, database contents may reset after a rebuild/restart; use a persistent database or object storage for permanent cloud history.")
try:
    history = read_history()
except Exception as exc:
    history = []
    st.warning(f"Could not load saved history: {exc}")

if history:
    history_cols = st.columns(min(3, len(history)))
    for idx, item in enumerate(history):
        with history_cols[idx % len(history_cols)]:
            st.image(item["image_png"], use_container_width=True)
            st.markdown(f"**{item.get('style') or 'Avatar'}**")
            st.caption(item.get("created") or "Date unavailable")
            st.download_button(
                "Download",
                data=item["image_png"],
                file_name=f"avatar_{item['id']}.png",
                mime="image/png",
                key=f"history_download_{item['id']}",
                use_container_width=True,
            )
            with st.expander("Prompt details"):
                st.write(item.get("prompt") or "No prompt saved.")
else:
    st.info("Your generated avatars will appear here.")

st.markdown('<div class="footer">AVATAR CREATOR AI · CAPSTONE PROJECT · PYTHON · STREAMLIT · DIFFUSERS</div>', unsafe_allow_html=True)
