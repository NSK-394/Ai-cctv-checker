# AI-Powered Real-Time CCTV Room Analysis System

A fully functional Python prototype that uses your laptop's **built-in webcam** as a CCTV feed, detects people and objects in real time with **YOLOv8**, and generates intelligent natural language scene descriptions using **OpenAI GPT-4o-mini** (or a zero-cost rule-based fallback).

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         main.py                             │
│              (Orchestration & Main Loop)                    │
└──────────┬───────────┬──────────────┬───────────────────────┘
           │           │              │
    ┌──────▼──────┐  ┌─▼──────────┐  │
    │ camera/     │  │ detection/ │  │
    │ capture.py  │  │ detector.py│  │
    │ WebcamCapt. │  │ SceneTrack.│  │
    └──────┬──────┘  └─────┬──────┘  │
           │               │         │
           │        ┌──────▼──────┐  │
           │        │ detection/  │  │
           │        │ tracker.py  │  │
           │        └──────┬──────┘  │
           │               │         │
           │        ┌──────▼──────────▼────┐
           │        │    ai_summary/        │
           │        │ rule_engine.py        │
           │        │ llm_summary.py        │
           │        └──────────────────────┘
           │
    ┌──────▼──────┐
    │  display/   │
    │   hud.py    │
    └─────────────┘
           │
    ┌──────▼──────┐
    │  OpenCV     │
    │  imshow()   │
    └─────────────┘
```

---

## Prerequisites

- **Python 3.9+**
- **pip**
- A working **webcam** (built-in or USB)
- Internet connection (first run only — to download the YOLOv8 model weights ~6 MB)
- *(Optional)* An **OpenAI API key** for GPT-4o-mini scene descriptions

---

## Installation

```bash
# 1. Clone / download the project
git clone <repo-url>
cd ai_cctv

# 2. Create and activate a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
#   Open .env in any text editor and fill in values as needed.
#   OPENAI_API_KEY is optional — leave blank to use the free rule engine.
```

---

## Running the Application

```bash
python main.py
```

On the **first launch**, ultralytics will automatically download `yolov8n.pt` (~6 MB) to your working directory. Subsequent launches are instant.

---

## Controls

| Key | Action |
|-----|--------|
| `q` | Quit the application cleanly |

---

## Running Without an OpenAI Key

The system works **completely offline** without an API key. Set `OPENAI_API_KEY` to empty (or omit it) in `.env` and the rule-based engine will generate descriptions like:

- *"The room appears to be empty."*
- *"Two people are in the room. A laptop is in use."*
- *"5 people are in the room. This looks like a group activity. Someone is using a phone."*

---

## What You'll See

- **Green boxes** → People  
- **Blue boxes** → Laptops  
- **Red boxes** → Cell phones  
- **Top-left panel** → FPS, person count, timestamp  
- **Bottom banner** → AI or rule-based scene summary  
- **Top-right ticker** → Most recent events (e.g. `PERSON_ENTERED`, `PHONE_USAGE_DETECTED`)

---

## Detected Events

| Event | Trigger |
|-------|---------|
| `PERSON_ENTERED` | Person count increased |
| `PERSON_LEFT` | Person count decreased |
| `ROOM_EMPTY` | No people detected |
| `ROOM_OCCUPIED` | First person appears in empty room |
| `GROUP_ACTIVITY` | 3 or more people detected |
| `PHONE_USAGE_DETECTED` | Cell phone visible + ≥1 person |
| `LAPTOP_USAGE_DETECTED` | Laptop visible + ≥1 person |

Events are **debounced** (5-second cooldown) to prevent log spam.

---

## Troubleshooting

### Camera not found / black screen
- Ensure no other app (Teams, Zoom, Skype) is using the webcam.
- Try changing `CAMERA_INDEX=1` (or `2`) in `.env`.
- On **Windows**: Check Device Manager → Cameras → confirm the device is enabled.
- On **Linux**: Run `ls /dev/video*` to verify the device exists.

### Low FPS (< 15 FPS)
- The nano model `yolov8n.pt` is already the lightest YOLOv8 variant.
- Close background applications to free CPU resources.
- Lower resolution by editing `DEFAULT_WIDTH`/`DEFAULT_HEIGHT` in `camera/capture.py`.
- Python multiprocessing is not used by design (to stay single-threaded and simple).

### YOLOv8 model download fails
- Ensure you have an internet connection on first run.
- Manually download `yolov8n.pt` from [ultralytics/assets](https://github.com/ultralytics/assets/releases) and place it in the `ai_cctv/` root, then update `model_path` in `.env` or `main.py`.

### OpenAI API errors
- Verify your API key is correct in `.env`.
- Check your OpenAI account quota at https://platform.openai.com/usage.
- The app automatically falls back to the rule engine on any API failure — you will not lose functionality.

---

## Project Structure

```
ai_cctv/
├── main.py                  # Entry point
├── .env.example             # Environment variable template
├── requirements.txt         # Dependencies
├── README.md                # This file
├── camera/
│   ├── __init__.py
│   └── capture.py           # WebcamCapture class
├── detection/
│   ├── __init__.py
│   ├── detector.py          # ObjectDetector (YOLOv8 wrapper)
│   └── tracker.py           # SceneTracker + event engine
├── ai_summary/
│   ├── __init__.py
│   ├── rule_engine.py       # Rule-based descriptions (no API)
│   └── llm_summary.py       # GPT-4o-mini integration
├── display/
│   ├── __init__.py
│   └── hud.py               # HUD overlay renderer
├── utils/
│   ├── __init__.py
│   └── logger.py            # Structured logger
└── logs/
    └── session_*.log        # Per-session log files (auto-created)
```
