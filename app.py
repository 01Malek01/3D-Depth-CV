import hashlib
import io
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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


def _load_ground_truth(upload, png_units_per_meter):
    """Read a ground-truth depth map in meters from a .npy file or a PNG (PNG value = meters * units)."""
    data = upload.getvalue()
    if upload.name.lower().endswith(".npy"):
        gt = np.load(io.BytesIO(data), allow_pickle=False)
    else:
        gt = np.asarray(Image.open(io.BytesIO(data)), dtype=np.float32) / png_units_per_meter
    gt = np.asarray(gt, dtype=np.float32)
    if gt.ndim != 2:
        raise ValueError(f"Ground-truth depth must be a single 2-D map, got shape {gt.shape}.")
    return gt


def _align_disparity(pred, gt_disp, valid):
    """Fit scale s and shift t so that s * pred + t matches the ground-truth disparity on valid pixels."""
    p = pred[valid].astype(np.float64)
    g = gt_disp[valid].astype(np.float64)
    A = np.stack([p, np.ones_like(p)], axis=1)
    s, t = np.linalg.lstsq(A, g, rcond=None)[0]
    return (s * pred + t).astype(np.float32)


def _depth_metrics(pred, gt, valid):
    p, g = pred[valid], gt[valid]
    ratio = np.maximum(p / g, g / p)
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "MAE": float(np.mean(np.abs(p - g))),
        "δ1": float(np.mean(ratio < 1.25)),
    }


def _edge_mask(depth, valid, keep=0.10):
    log_d = np.log(np.where(valid, depth, np.median(depth[valid])))
    gy, gx = np.gradient(log_d)
    mag = np.hypot(gx, gy)
    thr = np.quantile(mag, 1.0 - keep)
    return (mag >= thr) & (mag > 0)


def _boundary_f1(pred, gt, valid, tol=2):
    pe = _edge_mask(pred, valid)
    ge = _edge_mask(gt, valid)

    def dilate(mask):
        t = torch.from_numpy(mask.astype(np.float32))[None, None]
        return torch.nn.functional.max_pool2d(t, 2 * tol + 1, 1, tol)[0, 0].numpy() > 0

    precision = np.sum(pe & dilate(ge)) / max(np.sum(pe), 1)
    recall = np.sum(ge & dilate(pe)) / max(np.sum(ge), 1)
    return float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0


def _backproject(depth, valid, focal):
    h, w = depth.shape
    ys, xs = np.mgrid[0:h, 0:w]
    z = depth[valid]
    x = (xs[valid] - w / 2) * z / focal
    y = (ys[valid] - h / 2) * z / focal
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _chamfer(pred, gt, valid, focal, max_points=4000, seed=0):
    rng = np.random.default_rng(seed)
    P = _backproject(pred, valid, focal)
    G = _backproject(gt, valid, focal)
    P = P[rng.choice(len(P), min(max_points, len(P)), replace=False)]
    G = G[rng.choice(len(G), min(max_points, len(G)), replace=False)]
    d = torch.cdist(torch.from_numpy(P), torch.from_numpy(G)) ** 2
    return float(d.min(dim=1).values.mean() + d.min(dim=0).values.mean())


def evaluate_depth(raw, gt, focal):
    """Align one model's relative output to the ground truth and score it.

    The model output is treated as relative inverse depth (disparity). It is aligned to the
    ground-truth disparity with one scale and one shift, then converted back to depth.
    """
    valid = np.isfinite(gt) & (gt > 1e-3)
    gt_disp = np.where(valid, 1.0 / np.maximum(gt, 1e-6), 0.0).astype(np.float32)
    aligned = _align_disparity(raw, gt_disp, valid)
    pred = (1.0 / np.maximum(aligned, 1e-3)).astype(np.float32)
    metrics = _depth_metrics(pred, gt, valid)
    metrics["Boundary F1"] = _boundary_f1(pred, gt, valid)
    metrics["Chamfer"] = _chamfer(pred, gt, valid, focal)
    return metrics, pred


EVAL_METHODS = [("Depth Anything V2", predict_da2), ("DPT", predict_dpt), ("MiDaS", predict_midas)]
METRIC_NAMES = ["AbsRel", "RMSE", "MAE", "δ1", "Boundary F1", "Chamfer"]
LOWER_IS_BETTER = {"AbsRel", "RMSE", "MAE", "Chamfer"}
BAR_COLORS = ["#8b5cf6", "#00d9ff", "#f59e0b"]


def plot_metric_bars(rows):
    names = list(rows.keys())
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6))
    axes = axes.ravel()
    fig.patch.set_alpha(0)
    for ax, metric in zip(axes, METRIC_NAMES):
        values = [rows[n][metric] for n in names]
        ax.bar(range(len(names)), values, color=BAR_COLORS[: len(names)])
        arrow = "↓" if metric in LOWER_IS_BETTER else "↑"
        ax.set_title(f"{metric} {arrow}", color="#f8f5ff", fontsize=10)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right", color="#f4f3ff", fontsize=8)
        ax.tick_params(axis="y", colors="#f4f3ff", labelsize=8)
        ax.set_facecolor("none")
        for spine in ax.spines.values():
            spine.set_color("#51458a")
    fig.tight_layout()
    return fig


def error_map(pred, gt, valid):
    rel = np.where(valid, np.abs(pred - gt) / np.maximum(gt, 1e-6), 0.0)
    vmax = np.percentile(rel[valid], 95) if valid.any() else 1.0
    norm = np.clip(rel / max(vmax, 1e-6), 0.0, 1.0)
    return (plt.get_cmap("magma")(norm)[..., :3] * 255).astype(np.uint8)


st.markdown("---")
st.markdown("## 04 · Evaluation against ground truth")
st.write(
    "Upload one RGB image and its ground-truth depth. Every model runs on that image, is aligned "
    "to the ground truth (one scale and one shift, fitted in disparity), and is scored with the same metrics."
)

eval_cols = st.columns(3)
with eval_cols[0]:
    eval_rgb = st.file_uploader("RGB image", type=["png", "jpg", "jpeg", "webp"], key="eval_rgb")
with eval_cols[1]:
    eval_gt = st.file_uploader("Ground-truth depth (.npy in meters, or PNG)", type=["npy", "png"], key="eval_gt")
with eval_cols[2]:
    png_units = st.number_input(
        "PNG value per meter", min_value=1e-6, value=1000.0, key="eval_units",
        help="Only used for PNG ground truth. 1000 means the PNG stores millimetres.",
    )
    focal = st.number_input(
        "Focal length (pixels)", min_value=1.0, value=1000.0, key="eval_focal",
        help="Only used for the Chamfer distance.",
    )

if eval_rgb and eval_gt and st.button("Run evaluation", type="primary", key="run_eval"):
    try:
        image = Image.open(eval_rgb).convert("RGB")
        gt = _load_ground_truth(eval_gt, png_units)
        if gt.shape != (image.height, image.width):
            gt = np.asarray(Image.fromarray(gt).resize((image.width, image.height), Image.NEAREST), dtype=np.float32)
        rows, depths, errors = {}, {}, {}
        for name, fn in EVAL_METHODS:
            try:
                with st.spinner(f"Running {name} on {DEVICE.upper()}..."):
                    raw = np.asarray(fn(image), dtype=np.float32).squeeze()
                    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
                if raw.shape != gt.shape:
                    raise ValueError(f"model output {raw.shape} does not match ground truth {gt.shape}")
                rows[name], depths[name] = evaluate_depth(raw, gt, focal)
            except Exception as e:
                errors[name] = str(e)
        st.session_state["eval_result"] = {
            "image": np.asarray(image), "gt": gt, "rows": rows, "depths": depths, "errors": errors,
        }
    except Exception as e:
        st.error(f"Could not read the inputs: {e}")

result = st.session_state.get("eval_result")
if result:
    rows, depths, errors, gt = result["rows"], result["depths"], result["errors"], result["gt"]
    for name, message in errors.items():
        st.error(f"{name}: {message}")
    if rows:
        table = pd.DataFrame(rows).T[METRIC_NAMES]
        table.index.name = "Model"
        st.dataframe(table.round(4))
        st.pyplot(plot_metric_bars(rows))

        names = list(rows.keys())
        depth_cols = st.columns(len(names) + 2)
        depth_cols[0].image(result["image"], caption="Input", width="stretch")
        depth_cols[1].image(colorize(gt), caption="Ground truth", width="stretch")
        for col, name in zip(depth_cols[2:], names):
            col.image(colorize(depths[name]), caption=f"{name} · aligned depth", width="stretch")

        valid = np.isfinite(gt) & (gt > 1e-3)
        err_cols = st.columns(len(names))
        for col, name in zip(err_cols, names):
            col.image(error_map(depths[name], gt, valid), caption=f"{name} · absolute relative error", width="stretch")
