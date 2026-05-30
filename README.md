# SomethingPyTheat

## Docker run

Build and start the app:

```powershell
docker compose up --build
```

Open the service at `http://127.0.0.1:8005`.

## What is inside the container

- Python 3.10
- FFmpeg
- CPU PyTorch + torchaudio
- Demucs
- FastAPI + Uvicorn

## Notes

- The container mounts the project directory so changes to `main.py` and `index.html` are picked up on restart.
- Model/cache files are persisted in a named Docker volume.
