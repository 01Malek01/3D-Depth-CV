import importlib.util
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
REPO = ROOT / "Depth-Anything-V2"
REPO_URL = "https://github.com/DepthAnything/Depth-Anything-V2/archive/refs/heads/main.zip"
MIDAS = ROOT / "MiDaS"
MIDAS_URL = "https://github.com/isl-org/MiDaS/archive/refs/heads/master.zip"

CHECKPOINTS = [
    ("Depth Anything V2 ViT-B", "https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_vitb.pth",
     MODELS / "depth_anything_v2_vitb.pth", 389_961_218),
    ("DPT-Hybrid", "https://github.com/isl-org/MiDaS/releases/download/v3/dpt_hybrid_384.pt",
     MODELS / "dpt_hybrid_384.pt", 492_757_791),
    ("MiDaS small", "https://github.com/isl-org/MiDaS/releases/download/v2_1/midas_v21_small_256.pt",
     MODELS / "midas_v21_small_256.pt", 85_761_505),
]


def run(cmd):
    print("  $", " ".join(map(str, cmd)))
    subprocess.check_call([str(c) for c in cmd], cwd=ROOT)


def download_file(url, target, expected_size=None, attempts=12):
    """Download a file, resuming partial downloads and retrying dropped connections."""
    target = Path(target)
    if target.exists() and (expected_size is None or target.stat().st_size >= expected_size):
        print(f"  Already downloaded: {target.name}")
        return

    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, attempts + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "DepthLab-setup"}
        if existing:
            headers["Range"] = f"bytes={existing}-"

        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                status = getattr(response, "status", 200)
                if existing and status != 206:
                    # Server ignored the range request: start over.
                    existing = 0
                length = response.headers.get("Content-Length")
                total = (existing + int(length)) if (status == 206 and length) else (int(length) if length else None)
                mode = "ab" if existing else "wb"
                done = existing
                last_pct = -1
                with open(part, mode) as fh:
                    while True:
                        chunk = response.read(256 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            pct = int(done * 100 / total)
                            if pct != last_pct and pct % 2 == 0:
                                print(f"\r  {pct:3d}%  ({done / 1e6:6.1f} / {total / 1e6:6.1f} MB)", end="", flush=True)
                                last_pct = pct

            downloaded = part.stat().st_size
            if total is not None and downloaded < total:
                raise IOError(f"incomplete download ({downloaded} / {total} bytes)")
            if expected_size is not None and downloaded < expected_size:
                raise IOError(f"file too small ({downloaded} / {expected_size} bytes)")
            print()
            part.replace(target)
            print(f"  Saved {target.name}")
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and part.exists():
                part.replace(target)
                print(f"\n  Saved {target.name}")
                return
            print(f"\n  Attempt {attempt}/{attempts} failed: {exc}")
        except Exception as exc:
            print(f"\n  Attempt {attempt}/{attempts} failed: {exc}")
        if attempt < attempts:
            time.sleep(min(2 * attempt, 10))

    raise RuntimeError(f"Could not download {url}. Check your internet connection and rerun setup.py.")


def preload_midas():
    """Cache the MiDaS code and its small EfficientNet backbone."""
    import torch

    if (MIDAS / "hubconf.py").exists():
        def load(entry, **kwargs):
            return torch.hub.load(str(MIDAS), entry, source="local", **kwargs)
    else:
        def load(entry, **kwargs):
            return torch.hub.load("intel-isl/MiDaS", entry, trust_repo=True, **kwargs)

    for attempt in range(1, 6):
        try:
            load("MiDaS_small", pretrained=False)
            load("transforms")
            return
        except Exception as exc:
            print(f"  Attempt {attempt}/5 failed: {exc}")
            if attempt == 5:
                print("  WARNING: could not pre-cache the MiDaS backbone; it will be fetched on first use.")
            time.sleep(3)


print("1/6 Installing Python requirements...")
requirements = ROOT / "requirements.txt"
if not requirements.exists():
    sys.exit(f"Missing {requirements}. Re-create it before running setup.")
if sys.version_info < (3, 9) or sys.version_info >= (3, 14):
    print(f"WARNING: Python {sys.version.split()[0]} detected. PyTorch wheels are usually available for Python 3.9-3.13.")
run([sys.executable, "-m", "pip", "install", "-r", requirements])

print("2/6 Checking PyTorch and torchvision...")
if importlib.util.find_spec("torch") is None:
    print("  PyTorch not found. Installing CPU builds of torch + torchvision...")
    run([sys.executable, "-m", "pip", "install", "torch", "torchvision"])
else:
    import torch

    print(f"  Found torch {torch.__version__}")
    if importlib.util.find_spec("torchvision") is None:
        # torchvision versions move in lockstep with torch: torch 2.x -> torchvision 0.(x+15)
        try:
            minor = int(torch.__version__.split(".")[1])
        except (IndexError, ValueError):
            minor = 8
        torchvision_version = f"0.{minor + 15}.0"
        install_cmd = [sys.executable, "-m", "pip", "install", f"torchvision=={torchvision_version}"]
        if torch.version.cuda:
            cuda_tag = "cu" + torch.version.cuda.replace(".", "")
            install_cmd += ["--index-url", f"https://download.pytorch.org/whl/{cuda_tag}"]
        print(f"  torchvision is missing, installing {torchvision_version}...")
        run(install_cmd)
    else:
        print("  torchvision is already installed.")

print("3/6 Fetching method source code (Depth Anything V2 + MiDaS)...")
if not (REPO / "depth_anything_v2").is_dir():
    archive = ROOT / "Depth-Anything-V2-main.zip"
    try:
        run(["git", "clone", "https://github.com/DepthAnything/Depth-Anything-V2.git", REPO])
    except (OSError, subprocess.CalledProcessError):
        # Fallback for machines without git.
        print("  git unavailable, downloading repository zip instead...")
        urllib.request.urlretrieve(REPO_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(ROOT)
        extracted = ROOT / "Depth-Anything-V2-main"
        if extracted.exists() and not REPO.exists():
            extracted.rename(REPO)
        archive.unlink(missing_ok=True)
else:
    print("  Depth Anything V2 repository already present.")

if not (MIDAS / "hubconf.py").exists():
    archive = ROOT / "MiDaS-master.zip"
    try:
        run(["git", "clone", "https://github.com/isl-org/MiDaS.git", MIDAS])
    except (OSError, subprocess.CalledProcessError):
        # Fallback for machines without git.
        print("  git unavailable, downloading MiDaS zip instead...")
        urllib.request.urlretrieve(MIDAS_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(ROOT)
        extracted = ROOT / "MiDaS-master"
        if extracted.exists() and not MIDAS.exists():
            extracted.rename(MIDAS)
        archive.unlink(missing_ok=True)
else:
    print("  MiDaS source already present.")

print("4/6 Downloading model checkpoints (resumable)...")
for label, url, target, size in CHECKPOINTS:
    print(f"  {label}:")
    download_file(url, target, expected_size=size)

print("5/6 Pre-caching MiDaS hub code + backbone...")
preload_midas()

print("6/6 Verifying Depth Anything V2 checkpoint...")
import torch

sys.path.insert(0, str(REPO))
from depth_anything_v2.dpt import DepthAnythingV2

verify_model = DepthAnythingV2(encoder="vitb", features=128, out_channels=[96, 192, 384, 768])
verify_model.load_state_dict(torch.load(MODELS / "depth_anything_v2_vitb.pth", map_location="cpu"))
print("  Checkpoint loaded successfully.")

print("\nSetup complete.")
print("Start the app with:  python -m streamlit run app.py")
