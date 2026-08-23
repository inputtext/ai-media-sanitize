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

@app.post("/api/check")
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Hybrid Scanner: Checks EXIF, PNG Chunks, and Raw Binary."""
    image_bytes = await file.read()
    lower_bytes = image_bytes.lower()

    # 1. The Fallback: Raw Binary Search (Catches basic C2PA & SynthID)
    has_c2pa = b"c2pa" in lower_bytes
    has_synthid = b"synthid" in lower_bytes

    ai_metadata_found = False
    trigger_source = "Unknown"

    # 2. THE UPGRADE: Deep Metadata Extraction
    try:
        # Load the image in-memory to read chunks without saving it
        img = Image.open(io.BytesIO(image_bytes))

        # A. Check PNG Text Chunks (Catches Stable Diffusion, ComfyUI, NovelAI)
        if img.info:
            if "parameters" in img.info:
                ai_metadata_found = True
                trigger_source = "Stable Diffusion (AUTOMATIC1111) Parameters"
            elif "prompt" in img.info or "workflow" in img.info:
                ai_metadata_found = True
                trigger_source = "ComfyUI Node Graph"

        # B. Check EXIF Data (Catches DALL-E and standard tools)
        exif_data = img.getexif()
        if exif_data:
            # Tag 305 is the standard EXIF slot for 'Software'
            if 305 in exif_data:
                software_tag = str(exif_data[305]).lower()
                if "dall-e" in software_tag or "midjourney" in software_tag:
                    ai_metadata_found = True
                    trigger_source = str(exif_data[305])

    except Exception as e:
        print(f"Pillow extraction failed, falling back to byte search: {e}")

    # 3. Final Decision Logic
    if has_c2pa or has_synthid or ai_metadata_found:
        if not ai_metadata_found:
            trigger_source = "Google SynthID" if has_synthid else "C2PA Manifest"

        return JSONResponse(
            status_code=200,
            content={
                "detected": True,
                "message": "⚠️ AI PROVENANCE DETECTED",
                "details": f"AI footprints ({trigger_source}) were found in the file structure.",
                "manifest": {
                    "Scan Method": "Hybrid Dictionary & Binary Search",
                    "Primary Signature": trigger_source,
                }
            }
        )
    else:
        return JSONResponse(
            status_code=200,
            content={
                "detected": False,
                "message": "✅ NO AI DATA FOUND",
                "details": "This file is clean. No known AI signatures were detected.",
                "manifest": None
            }
        )
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Scans the image using raw binary analysis with strict AI provenance signatures."""
    image_bytes = await file.read()
    lower_bytes = image_bytes.lower()

    # STRICT SEARCH: We no longer trigger on JUMBF alone.
    # We look specifically for the C2PA standard or Google's SynthID
    has_c2pa = b"c2pa" in lower_bytes
    has_synthid = b"synthid" in lower_bytes

    # We can also look for standard AI engine watermarks (optional but helpful)
    has_midjourney = b"midjourney" in lower_bytes
    has_dalle = b"dall-e" in lower_bytes or b"openai" in lower_bytes

    if has_c2pa or has_synthid or has_midjourney or has_dalle:

        # Figure out exactly what triggered it
        trigger_source = "C2PA Manifest"
        if has_synthid: trigger_source = "Google SynthID"
        elif has_midjourney: trigger_source = "Midjourney Watermark"
        elif has_dalle: trigger_source = "OpenAI Watermark"

        return JSONResponse(
            status_code=200,
            content={
                "detected": True,
                "message": "⚠️ AI PROVENANCE DETECTED",
                "details": f"Cryptographic AI headers ({trigger_source}) were found in the binary stream.",
                "manifest": {
                    "Scan Method": "Deep Binary Byte Search",
                    "Primary Signature": trigger_source,
                    "Recommendation": "Run Sanitizer to strip metadata blocks."
                }
            }
        )
    else:
        return JSONResponse(
            status_code=200,
            content={
                "detected": False,
                "message": "✅ NO AI DATA FOUND",
                "details": "This file is clean. No C2PA or known AI generator signatures were detected.",
                "manifest": None
            }
        )
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Scans the image using raw binary analysis to prevent Rust-engine crashes."""
    image_bytes = await file.read()

    # Convert binary to lowercase for a case-insensitive, bulletproof search
    lower_bytes = image_bytes.lower()

    # Check for all major AI provenance signatures
    has_jumbf = b"jumbf" in lower_bytes
    has_c2pa = b"c2pa" in lower_bytes
    has_synthid = b"synthid" in lower_bytes # Catches Google's AI watermark

    if has_jumbf or has_c2pa or has_synthid:
        return JSONResponse(
            status_code=200,
            content={
                "detected": True,
                "message": "⚠️ AI PROVENANCE MANIFEST DETECTED",
                "details": "Cryptographic headers (C2PA/JUMBF/SynthID) were found in the binary stream.",
                "manifest": {
                    "Scan Method": "Deep Binary Byte Search",
                    "JUMBF Structure": "Present" if has_jumbf else "Missing",
                    "C2PA Signature": "Present" if has_c2pa else "Missing",
                    "SynthID Watermark": "Present" if has_synthid else "Missing",
                    "Recommendation": "Run Sanitizer to strip metadata blocks."
                }
            }
        )
    else:
        return JSONResponse(
            status_code=200,
            content={
                "detected": False,
                "message": "✅ NO C2PA DATA FOUND",
                "details": "This file is clean. No cryptographic provenance manifests were detected.",
                "manifest": None
            }
        )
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
