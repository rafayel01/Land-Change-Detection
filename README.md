# 🌍 LandSense — Satellite Land Change Detection

A full-stack application for detecting land cover changes between two satellite images, powered by **SatlasPretrain** (Sentinel2_SwinB_MI_RGB) from the Allen Institute for AI.

---

## 📁 Project Structure

```
Land-Change-Detection/
├── server/
│   ├── main.py                    # FastAPI backend
│   ├── requirements.txt           # Python dependencies
│   └── land_change_detector.html  # Frontend UI
├── serve.py                       # Static file server for frontend
└── README.md
```

---

## ⚙️ Prerequisites

- Python 3.10+
- pip
- A virtual environment (strongly recommended)

---

## 🚀 Setup (First Time Only)

### 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate
```

> You should see `(venv)` at the start of your terminal prompt.

### 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r server/requirements.txt
```

---

## 🖥️ Running the Application

You need **two terminals open at the same time** — one for the backend, one for the frontend.

---

### Terminal 1 — Backend (port 8000)

```bash
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

**Expected output:**
```
INFO:     Loading SatlasPretrain on cpu…
INFO:     SatlasPretrain + LandChangeDetector ready ✓
INFO:     Uvicorn running on http://0.0.0.0:8000
```

> ⚠️ Always use `python -m uvicorn` (not just `uvicorn`) to ensure the venv's Python is used.

---

### Terminal 2 — Frontend (port 3000)

```bash
python serve.py
```

**Expected output:**
```
  ╔══════════════════════════════════════════╗
  ║  🌍 LandSense Frontend                   ║
  ║  http://localhost:3000                    ║
  ╚══════════════════════════════════════════╝

  → Open: http://localhost:3000/land_change_detector.html
  → Backend must be running on: http://localhost:8000
```

> To serve on a different port: `python serve.py --port 5000`

---

### 3. Open the app

Go to: **http://localhost:3000/land_change_detector.html**

The header badge will show:
- 🟢 `SatlasPretrain` — model loaded successfully
- 🟡 `Heuristic fallback` — model unavailable, colour-based fallback active
- 🔴 `Backend offline` — backend is not running

---

## 🧪 Using the App

1. **Upload T1** — drag & drop or click the "Before" panel to load your first image
2. **Upload T2** — load the "After" image (same spatial area, different date)
3. **Click "Detect Changes"** — the backend runs segmentation on both images
4. **View results:**
   - **T1 map** — land cover classification of the before image
   - **T2 map** — land cover classification of the after image
   - **Change map** — orange pixels = changed land cover class
   - **Coverage table** — per-class area % at T1 and T2 with delta
   - **Transitions** — top class-to-class changes (e.g. `tree → developed`)

---

## 🗂️ Land Cover Classes

| ID | Class | Color |
|----|-------|-------|
| 0 | water | Steel blue |
| 1 | developed | Red |
| 2 | tree | Forest green |
| 3 | shrub | Yellow-green |
| 4 | grass | Light green |
| 5 | crop | Gold |
| 6 | bare | Tan |
| 7 | snow_ice | Near-white |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Service info and model status |
| `GET` | `/health` | Health check + model loaded flag |
| `POST` | `/detect` | Run change detection on two images |
| `GET` | `/classes` | List all land cover classes with RGB colours |

### `/detect` Request

```bash
curl -X POST http://localhost:8000/detect \
  -F "image_t1=@before.jpg" \
  -F "image_t2=@after.jpg"
```

### `/detect` Response

```json
{
  "map_t1_png":     "<base64 PNG>",
  "map_t2_png":     "<base64 PNG>",
  "change_map_png": "<base64 PNG>",
  "elapsed_ms":     842,
  "model_used":     "SatlasPretrain Sentinel2_SwinB_MI_RGB",
  "stats": {
    "change_pct":   23.4,
    "stable_pct":   76.6,
    "coverage":     [...],
    "transitions":  [...]
  }
}
```

Interactive API docs: **http://localhost:8000/docs**

---

## 🔧 Troubleshooting

### `ModuleNotFoundError: No module named 'PIL'`
The venv is not activated, or `uvicorn` is being called directly instead of via `python -m uvicorn`.
```bash
source venv/bin/activate
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend shows `Backend offline`
The backend is not running or is on a different port. Start it first:
```bash
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

---

## 📦 Requirements

```
fastapi
uvicorn[standard]
python-multipart
Pillow
numpy
torch
torchvision
satlaspretrain-models
pydantic
```

---

## 📚 References

- [SatlasPretrain — Allen Institute for AI](https://satlas-pretrain.allen.ai/)
- [satlaspretrain-models on GitHub](https://github.com/allenai/satlaspretrain_models)
- [SatlasPretrain — ICCV 2023 Paper](https://arxiv.org/abs/2211.15660)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)