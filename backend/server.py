from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List
from fastapi.staticfiles import StaticFiles
import zipfile
import cv2
import numpy as np
import io
import os
import tempfile
import sqlite3
import time
from PIL import Image


try:
    import c2pa
except ImportError:
    c2pa = None

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- DATABASE SETUP ---
DATA_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", tempfile.gettempdir()),
    "clean-ai-project",
)
os.makedirs(DATA_DIR, exist_ok=True)
DB_NAME = os.path.join(DATA_DIR, "analytics.db")

def init_db():
    """Initializes the SQLite database to track usage statistics."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS stats (
            id INTEGER PRIMARY KEY,
            total_files INTEGER,
            total_bytes INTEGER,
            c2pa_destroyed INTEGER,
            total_time_ms REAL
        )
    ''')
    cursor.execute('SELECT COUNT(*) FROM stats')
    if cursor.fetchone()[0] == 0:
        cursor.execute('INSERT INTO stats (total_files, total_bytes, c2pa_destroyed, total_time_ms) VALUES (0, 0, 0, 0)')
    conn.commit()
    conn.close()

init_db()

def update_stats(file_size, c2pa_found, time_ms):
    """Updates the persistent SQLite tracking metrics safely."""
    try:
        conn = sqlite3.connect(DB_NAME, timeout=10)
        cursor = conn.cursor()
        cursor.execute('''
            UPDATE stats SET
            total_files = total_files + 1,
            total_bytes = total_bytes + ?,
            c2pa_destroyed = c2pa_destroyed + ?,
            total_time_ms = total_time_ms + ?
            WHERE id = 1
        ''', (file_size, 1 if c2pa_found else 0, time_ms))
        conn.commit()
    except Exception as e:
        print(f"Database write skipped: {e}")
    finally:
        if 'conn' in locals():
            conn.close() # Guarantees the DB never locks!

@app.get("/api/analytics")
async def get_analytics():
    """Returns the current metrics for the frontend dashboard."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('SELECT total_files, total_bytes, c2pa_destroyed, total_time_ms FROM stats WHERE id = 1')
    row = cursor.fetchone()
    conn.close()

    if row and row[0] > 0:
        avg_time = row[3] / row[0]
        return {
            "total_files": row[0],
            "total_mb": round(row[1] / (1024 * 1024), 2),
            "c2pa_destroyed": row[2],
            "avg_time_ms": int(avg_time)
        }
    return {"total_files": 0, "total_mb": 0, "c2pa_destroyed": 0, "avg_time_ms": 0}

@app.get("/api/health")
async def health_check():
    return {"ok": True, "c2pa_reader_available": c2pa is not None}

from PIL import Image
import io

# Inspect metadata first; avoid pixel decoding and unnecessary full-file copies.
@app.post("/api/check")
def check_c2pa_metadata(file: UploadFile = File(...)):
    """Inspect metadata and literal provenance markers, not invisible watermarks."""
    started = time.perf_counter()
    trigger_source = None
    try:
        with Image.open(file.file) as img:
            if "parameters" in img.info:
                trigger_source = "Stable Diffusion (AUTOMATIC1111) Parameters"
            elif "prompt" in img.info or "workflow" in img.info:
                trigger_source = "ComfyUI Node Graph"
            software = str(img.getexif().get(305, ""))
            if "dall-e" in software.lower() or "midjourney" in software.lower():
                trigger_source = software
    except Exception as exc:
        print(f"Metadata extraction failed: {exc}")

    if trigger_source is None:
        file.file.seek(0)
        tail = b""
        found_c2pa = False
        while True:
            chunk = file.file.read(256 * 1024)
            if not chunk:
                break
            block = tail + chunk.lower()
            if b"synthid" in block:
                trigger_source = "SynthID text marker"
                break
            if not found_c2pa and b"c2pa" in block:
                found_c2pa = True
            tail = block[-6:]
        if trigger_source is None and found_c2pa:
            trigger_source = "C2PA text marker"

    elapsed = round((time.perf_counter() - started) * 1000, 2)
    return {
        "detected": trigger_source is not None,
        "message": "PROVENANCE CLUES FOUND" if trigger_source else "NO KNOWN MARKERS FOUND",
        "details": (
            f"Found {trigger_source}. This is a clue, not verified AI origin."
            if trigger_source else
            "No supported metadata or text markers found. This does not rule out AI generation or invisible watermarks."
        ),
        "manifest": {
            "Scan Method": "Metadata-first / bounded binary scan",
            "Primary Signature": trigger_source,
        } if trigger_source else None,
        "scan_time_ms": elapsed,
    }

@app.post("/api/sanitize")
def sanitize_media(file: UploadFile = File(...)):
    start_time = time.time()

    image_bytes = file.file.read()
    file_size = len(image_bytes)
    c2pa_found = b"JUMBF" in image_bytes or b"c2pa" in image_bytes

    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if img is None:
        return Response(status_code=400, content="Invalid Image")

    max_dim = 800
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    b, g, r = cv2.split(img)
    dft = cv2.dft(np.float32(b), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    magnitude, phase = cv2.cartToPolar(dft_shift[:,:,0], dft_shift[:,:,1])
    phase += (np.random.rand(*phase.shape) - 0.5) * 0.1
    x, y = cv2.polarToCart(magnitude, phase)
    dft_shift[:,:,0] = x
    dft_shift[:,:,1] = y

    idft_shift = np.fft.ifftshift(dft_shift)
    img_back = cv2.idft(idft_shift)
    img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
    cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)

    b_clean = np.uint8(img_back)
    img_clean = cv2.merge((b_clean, g, r))

    success, encoded_img = cv2.imencode('.png', img_clean)
    if not success:
        return Response(status_code=500, content="Could not encode sanitized image")

    time_taken_ms = (time.time() - start_time) * 1000
    update_stats(file_size, c2pa_found, time_taken_ms)

    headers = {
        "Content-Disposition": f'attachment; filename="sanitized_{os.path.splitext(file.filename or "image")[0]}.png"'
    }
    return Response(content=encoded_img.tobytes(), media_type="image/png", headers=headers)

@app.post("/api/sanitize/batch")
async def sanitize_batch(files: List[UploadFile] = File(...)):
    try:
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for file in files:
                start_time = time.time()
                image_bytes = await file.read()
                file_size = len(image_bytes)
                c2pa_found = b"JUMBF" in image_bytes or b"c2pa" in image_bytes

                img_array = np.frombuffer(image_bytes, np.uint8)
                img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

                if img is None:
                    continue

                b, g, r = cv2.split(img)
                dft = cv2.dft(np.float32(b), flags=cv2.DFT_COMPLEX_OUTPUT)
                dft_shift = np.fft.fftshift(dft)

                magnitude, phase = cv2.cartToPolar(dft_shift[:,:,0], dft_shift[:,:,1])
                phase += (np.random.rand(*phase.shape) - 0.5) * 0.1
                x, y = cv2.polarToCart(magnitude, phase)
                dft_shift[:,:,0], dft_shift[:,:,1] = x, y

                idft_shift = np.fft.ifftshift(dft_shift)
                img_back = cv2.magnitude(cv2.idft(idft_shift)[:,:,0], cv2.idft(idft_shift)[:,:,1])
                cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)

                img_clean = cv2.merge((np.uint8(img_back), g, r))
                _, encoded_img = cv2.imencode('.png', img_clean)

                update_stats(file_size, c2pa_found, (time.time() - start_time) * 1000)

                clean_filename = f"sanitized_{file.filename.split('.')[0]}.png"
                zip_file.writestr(clean_filename, encoded_img.tobytes())

        zip_buffer.seek(0)
        return Response(content=zip_buffer.getvalue(), media_type="application/zip")

    except Exception as e:
        return Response(status_code=500, content="Internal Server Error during batch processing.")

app.mount("/", StaticFiles(directory="public", html=True), name="public")
