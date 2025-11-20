# Speaker Identification & Verification Platform

This repository contains an end-to-end speaker recognition stack:

- **Training pipeline** to build a speaker classification backbone in TensorFlow (see `speaker_identification.py` and `sv/`).
- **Verification API** implemented with FastAPI (`api/main.py`) that exposes enrollment (`/register`) and verification (`/login`) endpoints backed by a MySQL template store.
- **Streamlit UI** (`api/streamlit_app.py`) that lets users register voice prints and log in with microphone recordings from a browser.
- **Dockerised MySQL** infrastructure (`docker-compose.yml`, `docker/mysql.sql`) to keep embeddings persistent.

The project was trained and evaluated on the **Speaker Recognition Dataset** from Kaggle (340 speakers) which follows the `Speaker_0001/*.wav` naming convention used throughout the manifests. Download link: https://www.kaggle.com/datasets/kongaevans/speaker-recognition-dataset. Unzip it into a `data2/` folder inside the repo (see *Dataset Setup* below).

---

## Repository Layout

| Path | Description |
|------|-------------|
| `api/` | FastAPI app (`main.py`), Streamlit UI (`streamlit_app.py`), MySQL helper (`db.py`). |
| `sv/` | Speaker verification model definition (`model.py`), training scripts, attention and ArcFace layers. |
| `tools/` | Helpers to normalise WAV files and build manifest CSVs. |
| `manifests/` | CSVs listing WAV paths and speaker IDs for train/val/test splits. |
| `checkpoints/` | Pretrained weights (e.g. `sv_data2_best.h5`). |
| `docker/` | MySQL initialisation SQL and environment file. |
| `Dockerfile` | Optional image used for exporting/converting models. |
| `speaker_identification.py` | End-to-end training notebook/script for the classification baseline. |

---

## Prerequisites

- Windows / macOS / Linux with Python **3.10**
- `pip` and `virtualenv` (or `python -m venv`)
- Docker Desktop (for the MySQL container)
- (Optional) Kaggle CLI to download the dataset programmatically

---

## Quick Start

```bash
git clone https://github.com/<your-org>/speaker-identification.git
cd speaker-identification

# Create & activate a virtual environment
python -m venv .venv
# PowerShell
.\.venv\Scripts\Activate

# Install root dependencies (training, tools, etc.)
pip install -r requirements.txt

# Install API/UI specific dependencies
pip install -r api/requirements.txt
```

### Dataset Setup
1. Download the **Speaker Recognition Dataset** from Kaggle: https://www.kaggle.com/datasets/kongaevans/speaker-recognition-dataset  
   ```bash
   kaggle datasets download -d kongaevans/speaker-recognition-dataset
   unzip speaker-recognition-dataset.zip -d data2
   ```
2. Verify the structure matches the manifests, e.g. `data2/Speaker_0001/*.wav`.
3. (Optional) Regenerate manifests if you change the dataset layout:
   ```bash
   python tools/make_manifests_from_data2.py
   ```
4. Training scripts expect manifests under `manifests/` and audio under `data2/`.

### Start the infrastructure
```bash
# Launch MySQL (Docker Desktop must be running)
docker compose up -d mysql
```
The MySQL container uses credentials in `docker/mysql.env` and executes `docker/mysql.sql` at boot to create the `voice_users` / `voice_logs` tables.

### Run the FastAPI backend
```bash
.\.venv\Scripts\python -m uvicorn api.main:app --reload
```
The server listens on `http://127.0.0.1:8000`. Key endpoints:

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/register` | Form upload of 2-4 WAV files to enrol a new speaker template. |
| `POST` | `/login` | Upload a single WAV to verify against a user (closed-set) or best match (open-set). |
| `GET`  | `/user/{user_id}` | Returns whether the user template exists. |

### Run the Streamlit UI
```bash
cd api
streamlit run streamlit_app.py
```
Use the toggle buttons at the top of the page to switch between *Register* and *Login*. The interface now exposes a single recorder (manual start/stop) for both flows.

---

## Docker Deployment

You can ship everything (API + Streamlit UI) in a single image. The Dockerfile installs both root and API requirements and adds a simple switch controlled by the `SERVICE` environment variable.

```bash
# 1. Start MySQL (still via docker compose)
docker compose up -d mysql

# 2. Build the image
docker build -t speaker-id .

# 3a. Run FastAPI (default SERVICE=api)
docker run --rm -p 8000:8000 \
  --network speaker-identification_default \
  -e MYSQL_HOST=mysql \
  -e MYSQL_USER=svuser \
  -e MYSQL_PASSWORD=svpass \
  -e MYSQL_DB=sv \
  speaker-id

# 3b. (Optional) Run Streamlit UI from the same image
docker run --rm -p 8501:8501 \
  --network speaker-identification_default \
  -e SERVICE=streamlit \
  -e API_BASE=http://speaker-api:8000 \
  --name speaker-ui \
  speaker-id
```

In the Streamlit command above, adjust `API_BASE` to point at the API container (you can start the API container with `--name speaker-api` and reference it via the compose network). Mount local folders (e.g., checkpoints) as volumes if you need to persist changes inside the container.

---

## Environment Configuration

The API reads the following environment variables (defaults shown):

| Variable | Default | Purpose |
|----------|---------|---------|
| `API_BASE` | `http://localhost:8000` | Streamlit -> FastAPI base URL. |
| `MYSQL_HOST` | `127.0.0.1` | MySQL address (container). |
| `MYSQL_PORT` | `3306` | MySQL port. |
| `MYSQL_USER` | `root` (overridden in docker env) | Database username. |
| `MYSQL_PASSWORD` | `password` | Password. |
| `MYSQL_DB` | `sv` | Database name. |
| `USE_SQLITE` | unset | (Removed) – API now always uses MySQL to avoid inconsistent logins. |

You can override them when running uvicorn, e.g.:
```bash
MYSQL_HOST=localhost MYSQL_USER=svuser MYSQL_PASSWORD=svpass uvicorn api.main:app --reload
```

---

## Training / Fine-tuning

1. Prepare the dataset using `speaker_identification.py` or the scripts inside `sv/`.
2. Launch training (example):
   ```bash
   python sv/train_sv.py \
      --train_manifest manifests/train_manifest.csv \
      --val_manifest manifests/val_manifest.csv \
      --output checkpoints/sv_data2_best.h5
   ```
3. Export / convert models using `export_model.py` or the provided `Dockerfile` (which installs `tf2onnx` and `onnx`). The Docker image ensures a reproducible environment for exporting to edge formats without polluting your local Python install.
4. Copy the resulting checkpoint into `checkpoints/` so the API can load it (`api/main.py` expects `checkpoints/sv_data2_best.h5` by default).

---

## Docker Notes

- **docker-compose.yml**: spins up a MySQL 8.0 container, mounts persistent volume `mysql_data`, and seeds the schema via `docker/mysql.sql`. This isolates the embedding store from local installations and keeps enrolments consistent across restarts.
- **Dockerfile**: lightweight Python 3.10 image that installs all training + export dependencies. Useful for CI/CD pipelines or when converting the trained Keras model to ONNX/TFLite using `export_model.py`.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `pip` conflict between TensorFlow 2.11 and protobuf | Ensure `protobuf<3.20` in root requirements; API requirements inherit from the venv. |
| Streamlit `AttributeError: rerun` | Fixed by `trigger_rerun()` compatibility layer (Streamlit 1.22 uses `st.experimental_rerun`). |
| Login saying "User not found" | Backend now exposes `/user/{id}` and always reads from MySQL—confirm the container is running and `voice_users` table has entries. |
| TypeError formatting `None` distances | Streamlit UI now guards distance/cosine output and shows `N/A` if the backend returns null. |

---

## Future Ideas

- Add speaker diarisation for multi-speaker recordings.
- Plug in WebRTC again once bandwidth issues are solved, or integrate mobile apps for recording.
- Expand dataset loaders for other corpora (Common Voice, Librispeech) and support multilingual training.

---

Happy hacking! If you have questions or run into issues when deploying to your environment, feel free to open an issue or contact the maintainer.

