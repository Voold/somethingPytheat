import os
import shutil
import uuid
import json
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import whisper_timestamped as whisper
from demucs.separate import main as demucs_separate
import tempfile
from pathlib import Path
import re
import subprocess
from typing import Optional

app = FastAPI(title="Karaoke Timing Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load Whisper model globally to avoid reloading on every request
# Using 'base' for a good balance of speed and accuracy
device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model("base", device=device)
_DEMUCS_READY: Optional[bool] = None


def is_demucs_ready() -> bool:
    global _DEMUCS_READY
    if _DEMUCS_READY is not None:
        return _DEMUCS_READY

    try:
        import demucs  # noqa: F401

        _DEMUCS_READY = True
    except Exception as e:
        print(f"Demucs disabled: dependency check failed ({e})")
        _DEMUCS_READY = False

    return _DEMUCS_READY


def ensure_ffmpeg_on_path() -> str:
    import imageio_ffmpeg

    ffmpeg_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
    shim_dir = Path(tempfile.gettempdir()) / "karaoke_ffmpeg"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim_path = shim_dir / "ffmpeg.exe"

    try:
        if not shim_path.exists():
            shutil.copy2(ffmpeg_exe, shim_path)
        chosen_exe = shim_path
    except Exception as e:
        print(f"FFmpeg shim setup failed, using bundled executable directly: {e}")
        chosen_exe = ffmpeg_exe

    ffmpeg_dir = str(shim_dir)
    path_value = os.environ.get("PATH", "")

    if ffmpeg_dir not in path_value:
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + path_value

    return str(chosen_exe)


FFMPEG_EXE = ensure_ffmpeg_on_path()

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "index.html"
EXPORT_ROOT = BASE_DIR / "export"
DEFAULT_JSONB_PATH = BASE_DIR / "claws.jsonb"
LANGUAGE_LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}


def build_karaoke_payload(
    session_id: str,
    full_text: str,
    segments: list,
    audio_duration: Optional[float] = None,
    source_audio_filename: Optional[str] = None,
    full_translated_text: Optional[str] = None,
    title: Optional[str] = None,
    title_translate: Optional[str] = None,
    description: Optional[str] = None,
    description_translate: Optional[str] = None,
    language_lvl: Optional[str] = None,
):
    return {
        "song_id": session_id,
        "source_audio_filename": source_audio_filename,
        "title": title,
        "title_translate": title_translate,
        "description": description,
        "description_translate": description_translate,
        "full_text": full_text,
        "full_translated_text": full_translated_text,
        "language_lvl": language_lvl,
        "audio_duration": round(float(audio_duration), 3) if audio_duration is not None else None,
        "segments": segments,
    }


@app.get("/")
async def index():
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="index.html not found")
    return FileResponse(INDEX_HTML)


@app.get("/export-folders")
async def list_export_folders():
    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    folders = ["."]
    folders.extend(
        sorted(
            item.name
            for item in EXPORT_ROOT.iterdir()
            if item.is_dir() and not item.name.startswith(".")
        )
    )
    return {"root": str(EXPORT_ROOT), "folders": folders}

def separate_vocals(audio_path: str, output_dir: str):
    """
    Uses Demucs to separate vocals from the track.
    Returns the path to the vocals track.
    """
    if not is_demucs_ready():
        # Fallback to original audio when Demucs dependencies are unavailable.
        return audio_path

    # Demucs command-line style call via its main function
    # -n htdemucs is the default high-quality model
    try:
        # Demucs sometimes fails to load compressed formats if ffmpeg/torchcodec
        # are missing. Convert input to WAV and pass WAV to Demucs to be safe.
        src_path = Path(audio_path)
        use_path = src_path
        temp_wav = None
        if src_path.suffix.lower() != ".wav":
            temp_wav = Path(output_dir) / (src_path.stem + "_demucs_input.wav")
            try:
                subprocess.run(
                    [FFMPEG_EXE, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_path), str(temp_wav)],
                    check=True,
                )
                use_path = temp_wav
            except Exception as e:
                print(f"FFmpeg convert failed, falling back to original: {e}")
                use_path = src_path

        # Ensure ffmpeg dir is in PATH so Demucs' subprocesses can find it
        try:
            ff_dir = str(Path(FFMPEG_EXE).parent)
            os.environ["PATH"] = ff_dir + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass

        demucs_separate(["-n", "htdemucs", "--two-stems", "vocals", "-o", output_dir, str(use_path)])
        # Demucs creates a folder structure: output_dir/htdemucs/filename/vocals.wav
        filename = Path(use_path).stem
        vocal_path = Path(output_dir) / "htdemucs" / filename / "vocals.wav"

        # Clean up temporary WAV if created
        if temp_wav is not None and temp_wav.exists():
            try:
                temp_wav.unlink()
            except Exception:
                pass

        return str(vocal_path)
    except Exception as e:
        print(f"Demucs skipped due to runtime error: {e}")
        return audio_path # Fallback to original audio if separation fails


def collect_timed_words(transcribe_result: dict):
    timed_words = []
    for segment in transcribe_result.get("segments", []):
        segment_end = segment.get("end")
        if segment_end is not None:
            segment_end = float(segment_end)
        for word in segment.get("words", []):
            text = (word.get("text") or "").strip()
            start = word.get("start")
            end = word.get("end")
            if not text or start is None or end is None:
                continue

            start = float(start)
            end = float(end)
            if end < start:
                end = start

            timed_words.append(
                {
                    "start": start,
                    "end": end,
                    "segment_end": segment_end if segment_end is not None else end,
                    "confidence": float(word.get("confidence") or 0.0),
                }
            )

    timed_words.sort(key=lambda w: w["start"])
    return timed_words


def parse_audio_duration_seconds(audio_path: Path) -> Optional[float]:
    if not audio_path.exists():
        return None

    try:
        result = subprocess.run(
            [FFMPEG_EXE, "-hide_banner", "-i", str(audio_path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        stderr = result.stderr or ""
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
        if not match:
            return None

        hours = int(match.group(1))
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600 + minutes * 60 + seconds
    except Exception:
        return None


def coerce_audio_duration(value) -> Optional[float]:
    if value in (None, ""):
        return None

    try:
        duration = float(value)
    except (TypeError, ValueError):
        return None

    if duration <= 0:
        return None

    return duration


def normalize_karaoke_segments(segments: list, audio_duration: Optional[float] = None):
    if not segments:
        return

    for segment in segments:
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or start)
        if end < start:
            end = start
        segment["start"] = round(start, 3)
        segment["end"] = round(end, 3)

    for index in range(len(segments) - 1):
        current = segments[index]
        next_start = float(segments[index + 1].get("start") or current["end"])
        current_end = float(current.get("end") or current["start"])
        if current_end > next_start:
            current_end = next_start
        if current_end < float(current["start"]):
            current_end = float(current["start"])
        current["end"] = round(current_end, 3)


def insert_silence_segments(segments: list, audio_duration: Optional[float] = None):
    if not segments:
        return segments

    expanded_segments = []
    previous_end = 0.0
    epsilon = 0.001

    for segment in segments:
        start = float(segment.get("start") or 0.0)
        end = float(segment.get("end") or start)
        if end < start:
            end = start

        if start - previous_end > epsilon:
            expanded_segments.append(
                {
                    "text": "",
                    "start": round(previous_end, 3),
                    "end": round(start, 3),
                    "words": [],
                }
            )

        normalized_segment = dict(segment)
        normalized_segment["start"] = round(start, 3)
        normalized_segment["end"] = round(end, 3)
        expanded_segments.append(normalized_segment)
        previous_end = end

    if audio_duration is not None and audio_duration > 0 and float(audio_duration) - previous_end > epsilon:
        expanded_segments.append(
            {
                "text": "",
                "start": round(previous_end, 3),
                "end": round(float(audio_duration), 3),
                "words": [],
            }
        )

    return expanded_segments


def build_strict_karaoke_json(
    session_id: str,
    lyrics: str,
    timed_words: list,
    audio_duration: Optional[float] = None,
    source_audio_filename: Optional[str] = None,
    full_translated_text: Optional[str] = None,
    title: Optional[str] = None,
    title_translate: Optional[str] = None,
    description: Optional[str] = None,
    description_translate: Optional[str] = None,
    language_lvl: Optional[str] = None,
):
    lyric_lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    full_text = lyrics.strip()

    if not lyric_lines:
        return build_karaoke_payload(
            session_id,
            full_text,
            [],
            audio_duration=audio_duration,
            source_audio_filename=source_audio_filename,
            full_translated_text=full_translated_text,
            title=title,
            title_translate=title_translate,
            description=description,
            description_translate=description_translate,
            language_lvl=language_lvl,
        )

    line_tokens = [re.findall(r"\S+", line) for line in lyric_lines]
    lyric_words = [token for tokens in line_tokens for token in tokens]

    if not lyric_words:
        return build_karaoke_payload(
            session_id,
            full_text,
            [],
            audio_duration=audio_duration,
            source_audio_filename=source_audio_filename,
            full_translated_text=full_translated_text,
            title=title,
            title_translate=title_translate,
            description=description,
            description_translate=description_translate,
            language_lvl=language_lvl,
        )

    if not timed_words:
        timed_words = [
            {
                "start": i * 0.35,
                "end": (i + 1) * 0.35,
                "confidence": 0.0,
            }
            for i in range(len(lyric_words))
        ]

    if len(timed_words) < len(lyric_words):
        last_end = timed_words[-1]["end"]
        avg_duration = max((timed_words[-1]["end"] - timed_words[0]["start"]) / len(timed_words), 0.2)
        for _ in range(len(lyric_words) - len(timed_words)):
            start = last_end
            end = start + avg_duration
            timed_words.append(
                {
                    "start": start,
                    "end": end,
                    "confidence": 0.0,
                }
            )
            last_end = end
    elif len(timed_words) > len(lyric_words):
        timed_words = timed_words[: len(lyric_words)]

    aligned_words = []
    for index, lyric_word in enumerate(lyric_words):
        timed_word = timed_words[index]
        aligned_words.append(
            {
                "word": lyric_word,
                "start": round(timed_word["start"], 3),
                "end": round(timed_word["end"], 3),
                "confidence": round(timed_word["confidence"], 2),
            }
        )

    segments = []
    cursor = 0
    for line, tokens in zip(lyric_lines, line_tokens):
        count = len(tokens)
        if count == 0:
            continue

        timed_slice = timed_words[cursor : cursor + count]
        words_slice = aligned_words[cursor : cursor + count]
        cursor += count
        segment_end = max(word["end"] for word in words_slice)
        source_segment_end = max(float(word.get("segment_end", word["end"])) for word in timed_slice)
        segments.append(
            {
                "text": line,
                "start": words_slice[0]["start"],
                "end": max(segment_end, source_segment_end),
                "words": words_slice,
            }
        )

    normalize_karaoke_segments(segments, audio_duration=audio_duration)
    segments = insert_silence_segments(segments, audio_duration=audio_duration)

    return build_karaoke_payload(
        session_id,
        full_text,
        segments,
        audio_duration=audio_duration,
        source_audio_filename=source_audio_filename,
        full_translated_text=full_translated_text,
        title=title,
        title_translate=title_translate,
        description=description,
        description_translate=description_translate,
        language_lvl=language_lvl,
    )


@app.post("/process-song")
async def process_song(
    audio: UploadFile = File(...),
    lyrics: str = Form(...),
    full_translated_text: Optional[str] = Form(None),
    title: Optional[str] = Form(None),
    title_translate: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    description_translate: Optional[str] = Form(None),
    language_lvl: Optional[str] = Form(None),
):
    # 1. Create a unique session ID and temp directory
    session_id = str(uuid.uuid4())
    temp_dir = Path(tempfile.gettempdir()) / f"karaoke_{session_id}"
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # 2. Save the uploaded audio file
        input_audio_path = temp_dir / audio.filename
        with input_audio_path.open("wb") as buffer:
            shutil.copyfileobj(audio.file, buffer)
        source_audio_filename = Path(audio.filename).name
        audio_duration = parse_audio_duration_seconds(input_audio_path)
            
        # 3. Separate Vocals (Optional but recommended)
        print(f"Separating vocals for {audio.filename}...")
        vocals_path = separate_vocals(str(input_audio_path), str(temp_dir))
        
        # 4. Run Whisper Alignment
        print("Starting Whisper alignment...")
        audio_data = whisper.load_audio(vocals_path)
        if audio_duration is None:
            audio_duration = len(audio_data) / 16000.0

        result = whisper.transcribe(
            model, 
            audio_data, 
            language="en",
            condition_on_previous_text=False,
            refine_whisper_precision=0.02,
            verbose=False,
        )
        
        # 5. Build strict lyrics output:
        # text comes from provided lyrics, timings come from Whisper words.
        if language_lvl and language_lvl not in LANGUAGE_LEVELS:
            raise HTTPException(
                status_code=400,
                detail="language_lvl must be one of A1, A2, B1, B2, C1, C2",
            )

        timed_words = collect_timed_words(result)
        karaoke_json = build_strict_karaoke_json(
            session_id,
            lyrics,
            timed_words,
            audio_duration=audio_duration,
            source_audio_filename=source_audio_filename,
            full_translated_text=full_translated_text,
            title=title,
            title_translate=title_translate,
            description=description,
            description_translate=description_translate,
            language_lvl=language_lvl,
        )
        normalize_karaoke_segments(karaoke_json.get("segments", []), audio_duration=audio_duration)
        karaoke_json["segments"] = insert_silence_segments(karaoke_json.get("segments", []), audio_duration=audio_duration)

        # Persist karaoke JSONB into export/ and return it (no audio files)
        EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
        if source_audio_filename:
            jsonb_name = Path(source_audio_filename).stem + ".jsonb"
        else:
            jsonb_name = f"{session_id}.jsonb"
        jsonb_path = EXPORT_ROOT / jsonb_name
        jsonb_path.write_text(json.dumps(karaoke_json, ensure_ascii=False, indent=2), encoding="utf-8")

        # Return the jsonb file to the client
        return FileResponse(str(jsonb_path), media_type="application/octet-stream", filename=jsonb_path.name)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    finally:
        # 6. Cleanup temp files to avoid disk growth
        try:
            if temp_dir.exists():
                shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"Failed to remove temp dir {temp_dir}: {e}")


@app.post("/save-jsonb")
async def save_jsonb(payload: dict):
    try:
        data = payload.get("data")
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="data must be an object")

        output_dir_value = payload.get("output_dir")

        source_audio_filename = data.get("source_audio_filename")
        if source_audio_filename:
            output_name = Path(str(source_audio_filename)).stem + ".jsonb"
        else:
            output_name = DEFAULT_JSONB_PATH.name

        audio_duration = coerce_audio_duration(data.get("audio_duration"))
        if source_audio_filename:
            audio_candidate = BASE_DIR / str(source_audio_filename)
            parsed_audio_duration = parse_audio_duration_seconds(audio_candidate)
            if audio_duration is None:
                audio_duration = parsed_audio_duration
            elif parsed_audio_duration is not None:
                audio_duration = max(audio_duration, parsed_audio_duration)

        normalize_karaoke_segments(data.get("segments", []), audio_duration=audio_duration)
        data["segments"] = insert_silence_segments(data.get("segments", []), audio_duration=audio_duration)

        EXPORT_ROOT.mkdir(parents=True, exist_ok=True)

        if output_dir_value in (None, "", "."):
            output_dir = EXPORT_ROOT
        else:
            safe_folder = Path(str(output_dir_value))
            if safe_folder.is_absolute() or any(part == ".." for part in safe_folder.parts):
                raise HTTPException(status_code=400, detail="Invalid output_dir")
            output_dir = EXPORT_ROOT / safe_folder

        output_path = output_dir / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)

        output_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "saved": True,
            "path": str(output_path),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)