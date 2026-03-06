"""
LandSense — Change Detection Backend
=====================================
FastAPI server powered by your LandChangeDetector + SatlasPretrain.

Run:
    python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000

Docs: http://localhost:8000/docs
"""

import io
import time
import base64
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("landsense")

# ─────────────────────────────────────────────
# CONSTANTS — kept in sync with your script
# ─────────────────────────────────────────────

LAND_COVER = {
    0: "water",
    1: "developed",
    2: "tree",
    3: "shrub",
    4: "grass",
    5: "crop",
    6: "bare",
    7: "snow_ice",
}

LAND_COVER_COLORS = {
    0: (70, 130, 180),
    1: (200, 50, 50),
    2: (34, 139, 34),
    3: (154, 205, 50),
    4: (144, 238, 144),
    5: (255, 215, 0),
    6: (210, 180, 140),
    7: (240, 248, 255),
}

NUM_CLASSES = len(LAND_COVER)
INPUT_SIZE = 512
CHANGE_COLOR = (255, 107, 53)
STABLE_COLOR = (18, 28, 30)

# ─────────────────────────────────────────────
# LandChangeDetector — your exact class
# ─────────────────────────────────────────────


class LandChangeDetector(nn.Module):
    """
    Siamese land change detector using SatlasPretrain MI backbone.
    Inputs: two co-registered Sentinel-2 RGB images (T1, T2)
    """

    def __init__(self, model, class_map=LAND_COVER, colors=LAND_COVER_COLORS):
        super().__init__()
        self.model = model
        self.classes = class_map
        self.colors = colors
        self.num_classes = len(class_map)

    def _predict(self, image):
        """Single forward pass → argmax class map."""
        self.model.eval()
        with torch.no_grad():
            output = self.model(image)
            # Model may return tuple of multi-scale feature maps
            if isinstance(output, (tuple, list)):
                logits = output[0]
            else:
                logits = output
            # Upsample to input spatial size if head output is smaller
            if logits.shape[-1] != image.shape[-1]:
                logits = F.interpolate(
                    logits,
                    size=(image.shape[-2], image.shape[-1]),
                    mode="bilinear",
                    align_corners=False,
                )
            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)  # (B, H, W)
        return pred, probs

    def forward(self, image_t1, image_t2):
        pred_t1, probs_t1 = self._predict(image_t1)
        pred_t2, probs_t2 = self._predict(image_t2)

        change_mask = pred_t1 != pred_t2

        stats_t1, stats_t2 = {}, {}
        for idx, name in self.classes.items():
            stats_t1[name] = (pred_t1 == idx).float().mean().item() * 100
            stats_t2[name] = (pred_t2 == idx).float().mean().item() * 100

        transitions = {}
        changed_t1 = pred_t1[change_mask]
        changed_t2 = pred_t2[change_mask]
        for fc, tc in zip(changed_t1.tolist(), changed_t2.tolist()):
            key = (self.classes[fc], self.classes[tc])
            transitions[key] = transitions.get(key, 0) + 1
        transitions = dict(sorted(transitions.items(), key=lambda x: -x[1]))

        class_delta = {
            name: round(stats_t2[name] - stats_t1[name], 2)
            for name in self.classes.values()
        }

        return {
            "pred_t1": pred_t1,
            "pred_t2": pred_t2,
            "probs_t1": probs_t1,
            "probs_t2": probs_t2,
            "change_mask": change_mask,
            "change_pct": change_mask.float().mean().item() * 100,
            "stats_t1": stats_t1,
            "stats_t2": stats_t2,
            "class_delta": class_delta,
            "transitions": transitions,
        }

    def colorize(self, pred_map: torch.Tensor) -> np.ndarray:
        """Class index map (B, H, W) → RGB image (H, W, 3) uint8."""
        pred_np = pred_map.squeeze(0).cpu().numpy()
        h, w = pred_np.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for idx, color in self.colors.items():
            rgb[pred_np == idx] = color
        return rgb

    def colorize_change(
        self, change_mask: torch.Tensor, pred_t2: torch.Tensor
    ) -> np.ndarray:
        """
        Change mask → RGB image.
        Changed pixels: T2 class colour blended with orange.
        Stable pixels: dark background.
        """
        ch = change_mask.squeeze(0).cpu().numpy()
        pred_np = pred_t2.squeeze(0).cpu().numpy()
        h, w = ch.shape

        # Vectorised blend — no pixel loop
        rgb = np.full((h, w, 3), STABLE_COLOR, dtype=np.float32)
        for idx, color in self.colors.items():
            mask = (pred_np == idx) & ch
            if mask.any():
                blended = (
                    np.array(color, dtype=np.float32) * 0.55
                    + np.array(CHANGE_COLOR, dtype=np.float32) * 0.45
                )
                rgb[mask] = blended

        return np.clip(rgb, 0, 255).astype(np.uint8)


# ─────────────────────────────────────────────
# MODEL LOADING — once at startup
# ─────────────────────────────────────────────

detector: LandChangeDetector = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    global detector
    try:
        import satlaspretrain_models

        log.info(f"Loading SatlasPretrain on {DEVICE}…")
        wm = satlaspretrain_models.Weights()
        model = wm.get_pretrained_model(
            model_identifier="Sentinel2_SwinB_MI_RGB",
            fpn=True,
            head=satlaspretrain_models.Head.SEGMENT,
            num_categories=NUM_CLASSES,
        )
        model.to(DEVICE)
        model.eval()
        detector = LandChangeDetector(model)
        log.info("SatlasPretrain + LandChangeDetector ready ✓")
    except Exception as e:
        log.error(f"Could not load SatlasPretrain: {e}")
        detector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

transform = T.Compose([T.ToTensor()])  # PIL → [0,1] tensor C×H×W


def read_upload(upload: UploadFile) -> torch.Tensor:
    """UploadFile → normalised (1, 3, H, W) float32 tensor on DEVICE."""
    try:
        raw = upload.file.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        tensor = transform(img).unsqueeze(0).to(DEVICE)
        return tensor
    except Exception as e:
        raise HTTPException(400, f"Cannot read '{upload.filename}': {e}")


def to_base64_png(arr: np.ndarray) -> str:
    """numpy (H, W, 3) uint8 → base64-encoded PNG string."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def build_stats(result: dict) -> dict:
    """Convert detector output dict → JSON-serialisable stats."""
    changed = int(result["change_mask"].sum().item())
    total = result["pred_t1"].numel()

    name_to_idx = {v: k for k, v in LAND_COVER.items()}

    coverage = [
        {
            "class": LAND_COVER[idx],
            "rgb": list(LAND_COVER_COLORS[idx]),
            "pct_t1": round(result["stats_t1"][LAND_COVER[idx]], 2),
            "pct_t2": round(result["stats_t2"][LAND_COVER[idx]], 2),
            "delta": result["class_delta"][LAND_COVER[idx]],
        }
        for idx in range(NUM_CLASSES)
    ]

    transitions = [
        {
            "from": from_name,
            "to": to_name,
            "from_rgb": list(LAND_COVER_COLORS[name_to_idx[from_name]]),
            "to_rgb": list(LAND_COVER_COLORS[name_to_idx[to_name]]),
            "count": count,
            "pct_of_changed": round(count / max(changed, 1) * 100, 1),
        }
        for (from_name, to_name), count in list(result["transitions"].items())[:12]
    ]

    return {
        "total_pixels": total,
        "changed_pixels": changed,
        "change_pct": round(result["change_pct"], 2),
        "stable_pct": round(100 - result["change_pct"], 2),
        "coverage": coverage,
        "transitions": transitions,
    }


# ─────────────────────────────────────────────
# APP
# ─────────────────────────────────────────────

app = FastAPI(
    title="LandSense Change Detection API",
    description="Powered by SatlasPretrain Sentinel2_SwinB_MI_RGB + LandChangeDetector",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["health"])
def root():
    return {
        "service": "LandSense Change Detection API",
        "status": "ok",
        "model": "SatlasPretrain Sentinel2_SwinB_MI_RGB" if detector else "not loaded",
        "device": str(DEVICE),
        "num_classes": NUM_CLASSES,
        "classes": list(LAND_COVER.values()),
    }


@app.get("/health", tags=["health"])
def health():
    return {
        "ok": True,
        "model_loaded": detector is not None,
        "device": str(DEVICE),
    }


@app.post("/detect", tags=["detection"])
async def detect_changes(
    image_t1: UploadFile = File(..., description="Before image (T1)"),
    image_t2: UploadFile = File(..., description="After image (T2)"),
):
    """
    Run LandChangeDetector on two satellite images.

    Returns:
    - `map_t1_png`     : base64 PNG — T1 land cover (colorized)
    - `map_t2_png`     : base64 PNG — T2 land cover (colorized)
    - `change_map_png` : base64 PNG — change mask (orange = changed)
    - `stats`          : coverage table + top-12 transition matrix
    - `elapsed_ms`     : total server-side processing time
    - `model_used`     : model identifier
    """
    if detector is None:
        raise HTTPException(
            503,
            "Model not loaded — check that satlaspretrain-models is installed "
            "and the server started without errors.",
        )

    t0 = time.time()
    log.info(f"→ {image_t1.filename}  |  {image_t2.filename}")

    # Validate extensions
    allowed = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")
    for up in [image_t1, image_t2]:
        if not (
            (up.content_type or "").startswith("image/")
            or (up.filename or "").lower().endswith(allowed)
        ):
            raise HTTPException(400, f"Unsupported file: {up.filename}")

    # Load images → tensors
    t1 = read_upload(image_t1)
    t2 = read_upload(image_t2)

    # Run detector
    result = detector(t1, t2)

    # Render maps
    rgb_t1 = detector.colorize(result["pred_t1"])
    rgb_t2 = detector.colorize(result["pred_t2"])
    rgb_change = detector.colorize_change(result["change_mask"], result["pred_t2"])

    stats = build_stats(result)
    elapsed = round((time.time() - t0) * 1000)
    log.info(f"✓ Done in {elapsed}ms — {stats['change_pct']}% pixels changed")

    return JSONResponse(
        {
            "map_t1_png": to_base64_png(rgb_t1),
            "map_t2_png": to_base64_png(rgb_t2),
            "change_map_png": to_base64_png(rgb_change),
            "stats": stats,
            "elapsed_ms": elapsed,
            "model_used": "SatlasPretrain Sentinel2_SwinB_MI_RGB",
        }
    )


@app.get("/classes", tags=["metadata"])
def get_classes():
    """Return all 8 land cover class definitions with RGB colours."""
    return {
        "classes": [
            {"id": idx, "name": LAND_COVER[idx], "rgb": list(LAND_COVER_COLORS[idx])}
            for idx in range(NUM_CLASSES)
        ]
    }
