import hashlib
import io
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch
from PIL import Image

st.set_page_config(page_title="DepthLab | Monocular Depth", page_icon="🔮", layout="wide")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 10% 0%, #25204d 0, #101426 42%, #090d19 100%); color:#f4f3ff;}
h1,h2,h3 {color:#f8f5ff !important;}
section[data-testid="stSidebar"] {background:#17152f;}
div.stButton>button {background:linear-gradient(90deg,#8b5cf6,#00d9ff);color:white;border:0;border-radius:12px;font-weight:700;}
div[data-testid="stFileUploader"] {background:#171d35;border:1px dashed #00d9ff;border-radius:16px;padding:12px;}
.method-card {padding:18px;border-radius:18px;background:linear-gradient(135deg,#211d43,#142c40);border:1px solid #51458a;}
.small-note {color:#b8c2df;}
</style>
""", unsafe_allow_html=True)

st.title("🔮 DepthLab")
st.caption("Monocular Depth Estimation · Research + Real Model Inference")
st.markdown('<div class="method-card">Upload one image in each method section. Each demo runs its corresponding pretrained model and displays the predicted depth map. First-time setup requires internet to download repositories and weights; after setup, inference can run offline.</div>', unsafe_allow_html=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
st.sidebar.markdown("## ⚙️ Runtime")
st.sidebar.success(f"Device: {DEVICE.upper()}")
if DEVICE == "cuda":
    st.sidebar.caption(torch.cuda.get_device_name(0))
else:
    st.sidebar.caption("CPU mode may be slower.")

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "models"

st.sidebar.markdown("---")
st.sidebar.markdown("### 🔧 First-time setup")
st.sidebar.code("python setup.py", language="bash")
st.sidebar.caption("Installs requirements, fetches the method source code (Depth Anything V2 + MiDaS), downloads all model checkpoints, and pre-caches the MiDaS backbone.")


def _load_checkpoint(path):
    """Load a checkpoint file and return a plain state dict.

    MiDaS/DPT release files store the weights inside {"model": state_dict, ...}
    (sometimes with optimizer state), while Depth Anything V2 ships a plain
    state dict. This normalizes both layouts.
    """
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 2.0 does not accept weights_only
        state = torch.load(path, map_location="cpu")
    except Exception:
        state = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and isinstance(state.get("model"), dict):
        state = state["model"]
    return state


MIDAS_DIR = ROOT / "MiDaS"


def _load_midas_hub(entry, **kwargs):
    """Load a MiDaS hub entry from the bundled source, or from GitHub if absent."""
    if (MIDAS_DIR / "hubconf.py").exists():
        return torch.hub.load(str(MIDAS_DIR), entry, source="local", **kwargs)
    return torch.hub.load("intel-isl/MiDaS", entry, trust_repo=True, **kwargs)


@st.cache_resource(show_spinner="Loading Depth Anything V2...")
def load_da2():
    repo = ROOT / "Depth-Anything-V2"
    if not (repo / "depth_anything_v2").is_dir():
        raise FileNotFoundError(
            f"Depth Anything V2 repository not found at {repo}. Run `python setup.py` first."
        )
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from depth_anything_v2.dpt import DepthAnythingV2

    ckpt = WEIGHTS / "depth_anything_v2_vitb.pth"
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}. Run `python setup.py` first.")

    model = DepthAnythingV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
    model.load_state_dict(_load_checkpoint(ckpt))
    return model.to(DEVICE).eval()


@st.cache_resource(show_spinner="Loading DPT...")
def load_dpt():
    # The intel-isl/DPT repo has no hubconf.py, so torch.hub cannot load it directly.
    # The same DPT models are published through the MiDaS hub instead.
    ckpt = WEIGHTS / "dpt_hybrid_384.pt"
    model = _load_midas_hub("DPT_Hybrid", pretrained=not ckpt.exists())
    if ckpt.exists():
        model.load_state_dict(_load_checkpoint(ckpt))
    model = model.to(DEVICE).eval()
    transforms = _load_midas_hub("transforms")
    return model, transforms.dpt_transform


@st.cache_resource(show_spinner="Loading MiDaS...")
def load_midas():
    # MiDaS_small is a lightweight MiDaS model (~86 MB) that does not need the
    # extra 340 MB ResNeXt backbone required by the original MiDaS v2.1 entry.
    ckpt = WEIGHTS / "midas_v21_small_256.pt"
    model = _load_midas_hub("MiDaS_small", pretrained=not ckpt.exists())
    if ckpt.exists():
        model.load_state_dict(_load_checkpoint(ckpt))
    model = model.to(DEVICE).eval()
    transforms = _load_midas_hub("transforms")
    return model, transforms.small_transform


def _normalize(depth):
    d = np.asarray(depth, dtype=np.float32).squeeze()
    d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)

    # Use robust percentiles so a few extreme pixels do not wash out the map.
    lo, hi = np.percentile(d, 1.0), np.percentile(d, 99.0)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-8:
        lo, hi = float(d.min()), float(d.max())
    return np.clip((d - lo) / (hi - lo + 1e-8), 0.0, 1.0)


def colorize(depth):
    cmap = plt.get_cmap("turbo")
    return (cmap(_normalize(depth))[..., :3] * 255).astype(np.uint8)


def show_result(image, depth, method):
    depth = np.asarray(depth, dtype=np.float32).squeeze()
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Original image", use_container_width=True)
    with col2:
        st.image(colorize(depth), caption=f"{method} · Colorized depth", use_container_width=True)
    with st.expander("Depth output details"):
        st.image((_normalize(depth) * 255).astype("uint8"),
                 caption="Normalized grayscale depth", use_container_width=True)
        st.caption("These models generally predict relative depth unless a metric-depth checkpoint is specifically used. Brightness/color indicates relative ordering, not meters.")


def _tensor_to_depth(y, height, width):
    """Turn a model output tensor into a 2-D numpy depth map."""
    if isinstance(y, (list, tuple)):
        y = y[-1]
    if y.ndim == 4:
        y = y[:, 0]
    elif y.ndim == 2:
        y = y[None]
    y = torch.nn.functional.interpolate(
        y.unsqueeze(1), size=(height, width), mode="bicubic", align_corners=False
    )
    return y.squeeze().detach().float().cpu().numpy()


def predict_da2(pil):
    model = load_da2()
    # Depth Anything V2's infer_image expects OpenCV-style BGR input (it converts to RGB internally).
    arr = cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)
    with torch.inference_mode():
        depth = model.infer_image(arr)
    return np.asarray(depth, dtype=np.float32).squeeze()


def predict_dpt(pil):
    model, transform = load_dpt()
    image = pil.convert("RGB")
    x = transform(np.array(image)).to(DEVICE)
    with torch.inference_mode():
        y = model(x)
    return _tensor_to_depth(y, image.height, image.width)


def predict_midas(pil):
    model, transform = load_midas()
    image = pil.convert("RGB")
    x = transform(np.array(image)).to(DEVICE)
    with torch.inference_mode():
        y = model(x)
    return _tensor_to_depth(y, image.height, image.width)


st.caption("Upload an image and the depth map is computed automatically. Use the Run button to recompute it (the result stays visible after downloads or other interactions).")

methods = [
    ("Depth Anything V2", "Teacher–student learning with large-scale pseudo-labeled real images.", predict_da2,
     "Depth Anything V2 uses a DINOv2-based encoder and a DPT-style decoder. The default checkpoint predicts relative depth."),
    ("DPT", "Vision Transformer features combined into dense prediction maps.", predict_dpt,
     "DPT uses transformer representations and multi-scale reassembly/fusion for dense prediction."),
    ("MiDaS", "Robust monocular depth estimation trained across mixed datasets.", predict_midas,
     "MiDaS emphasizes cross-dataset generalization. This demo uses the lightweight MiDaS_small variant for fast, reliable inference. Output is generally relative/inverse-depth-like, not calibrated meters.")
]

for i, (name, subtitle, fn, explanation) in enumerate(methods, 1):
    st.markdown("---")
    st.markdown(f"## {i:02d} · {name}")
    st.write(subtitle)
    st.info(explanation)

    uploaded = st.file_uploader(f"Upload an image for {name}", type=["png", "jpg", "jpeg", "webp"], key=f"upload_{i}")
    if not uploaded:
        continue

    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Selected input", width=360)

    signature = hashlib.md5(uploaded.getvalue()).hexdigest()
    sig_key, result_key = f"signature_{i}", f"depth_{i}"

    # A newly uploaded image invalidates the previous result and triggers one automatic run.
    is_new_upload = st.session_state.get(sig_key) != signature
    if is_new_upload:
        st.session_state[sig_key] = signature
        st.session_state.pop(result_key, None)

    run_clicked = st.button(f"Run {name}", key=f"run_{i}", type="primary")

    if is_new_upload or run_clicked:
        try:
            with st.spinner(f"Running {name} on {DEVICE.upper()}..."):
                depth = np.asarray(fn(image), dtype=np.float32)
            st.session_state[result_key] = depth
        except Exception as e:
            st.session_state[result_key] = None
            st.error(f"Could not run {name}: {e}")
            st.info("Run `python setup.py` once (with internet) to install requirements and download the model files.")
            with st.expander("Show technical details"):
                st.exception(e)

    depth = st.session_state.get(result_key)
    if depth is not None:
        show_result(image, depth, name)
        png_buffer = io.BytesIO()
        Image.fromarray(colorize(depth)).save(png_buffer, format="PNG")
        st.download_button(
            "Download depth map (PNG)",
            data=png_buffer.getvalue(),
            file_name=f"{name.lower().replace(' ', '_')}_depth_rgb.png",
            mime="image/png",
            key=f"download_{i}",
        )
