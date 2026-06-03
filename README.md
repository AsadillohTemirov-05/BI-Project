# Patong Car Counter

YOLO11-based vehicle line-crossing counter over a Patong Phuket CCTV stream,
with a SQLite store, a FastAPI service, a Streamlit dashboard, and a
LlamaIndex + OpenAI text-to-SQL chat that answers natural-language questions
about the traffic data.

```
YouTube live stream  ──[yt-dlp + ffmpeg]──►  data/raw/day1.mp4
                                                 │
                                                 ▼
                                      detector/count_line.py
                                      (YOLO11 + ByteTrack + LineZone)
                                                 │
                                                 ▼
                                      data/out/day1.events.jsonl
                                                 │
                                                 ▼
                                            db/ingest.py
                                                 │
                                                 ▼
            ┌─────────────────  data/counts.db  ◄──── db/synth.py (29 fake days)
            │                        │
            ▼                        ▼
       api/main.py             rag/engine.py
       (FastAPI)               (LlamaIndex + gpt-4o-mini)
            │                        ▲
            └────────────────────────┤
                                     │
                                ui/app.py
                                (Streamlit)
```

## Setup

Requires Python 3.14, ffmpeg in PATH.

```powershell
python -m venv env
env\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env   # then fill in OPENAI_API_KEY
```

## Run the full pipeline

```powershell
# 1. Record a chunk of the live stream
$m3u8 = & env\Scripts\yt-dlp.exe -f 95 -g "https://www.youtube.com/live/_nvG0c9keWI"
& ffmpeg -y -i $m3u8 -t 3600 -c copy data\raw\day1.mp4

# 2. Baseline detection (sanity check the model)
python -m detector.detect --input data\raw\sample.mp4 --output data\out\sample_annotated.mp4

# 3. Line-crossing counter -> JSONL events
python -m detector.count_line --input data\raw\day1.mp4 --annotate

# 4. Ingest day 1 + generate 29 synthetic days
python -m db.ingest data\out\day1.events.jsonl --source-day 2026-05-30
python -m db.synth --days 29 --start 2026-05-01 --seed 42

# 5. Start API + UI (two terminals)
uvicorn api.main:app --reload
streamlit run ui/app.py
```

Open http://localhost:8501 for the dashboard and chat.

## Fine-tuning (optional, improves car detection on this specific scene)

1. `python notebooks/extract_frames.py` — samples 325 frames into `data/frames/`.
2. Upload `data/frames/` to your Roboflow project, label cars, export YOLOv11.
3. Open `notebooks/finetune_colab.ipynb` in Google Colab (T4 GPU).
4. Fill in your Roboflow API key + project info, run all cells, download `best.pt`.
5. Place it at `detector/weights/best.pt`.
6. Rerun the counter with `--weights detector/weights/best.pt`.

## Example questions for the chat

- *What was the peak hour yesterday?*
- *How many cars crossed last week?*
- *Which day of the week is busiest?*
- *Compare Tuesday vs Saturday traffic.*
- *What's the hourly pattern on weekends?*

The Streamlit chat shows the generated SQL under an expander for each answer.

## Cost

Only the chat hits a paid API. Each question makes two `gpt-4o-mini` calls
(text→SQL, then SQL-result→prose) ≈ $0.0002/question. 1000 questions ≈ $0.20.

## Repo layout

```
detector/        YOLO detection + line counter
db/              SQLAlchemy models, ingest, synthetic generator
api/             FastAPI service
ui/              Streamlit dashboard + chat
rag/             LlamaIndex text-to-SQL engine
notebooks/       Frame sampler + Colab fine-tune notebook
data/raw/        Recorded video chunks
data/out/        Annotated videos + JSONL crossings + logs
data/frames/     Sampled frames for Roboflow labeling
data/counts.db   SQLite database
```

## Pretrained vs fine-tuned

Both detectors were run on the same 3-min clip `data/raw/day1_test.mp4` (5400
frames @ 720p, Patong night street). Same line position, same anchor, same
ByteTrack settings — only the weights changed.

| weights | in | out | total | classes detected |
| --- | --- | --- | --- | --- |
| `yolo11n.pt` (pretrained, COCO car/bus/truck filter) | 7 | 37 | **44** | car, truck (no motorbikes) |
| `best.pt` (fine-tuned on 1038 frames, 5 classes) | 9 | 52 | **61** | all (car, bus, motorcycle, truck, vehicles) |

The fine-tuned model catches **+39% more crossings** because (a) motorbikes
now count (they're filtered out of the COCO pretrained run), and (b) the model
learned this specific camera angle/lighting. Validation set mAP50 = 0.71,
mAP50-95 = 0.57 — solid for ~1000 training images.

Trade-off observed: the fine-tuned model occasionally boxes static scene
objects (parked carts, cardboard) as "vehicles". Net effect is still positive
— more recall, modest false-positive rate — but a future iteration could
clean this up by adding "negative" frames (no vehicles) to the training set
or training without the umbrella `vehicles` class.
