from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List  # <-- NEW: Required for batch file lists
from fastapi.staticfiles import StaticFiles
import zipfile         # <-- NEW: Required to create the .zip download
import cv2
import numpy as np
from PIL import Image
import io
import os
import tempfile
import sqlite3
import time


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
    # Insert initial row if it doesn't exist
    cursor.execute('SELECT COUNT(*) FROM stats')
    if cursor.fetchone()[0] == 0:
        cursor.execute('INSERT INTO stats (total_files, total_bytes, c2pa_destroyed, total_time_ms) VALUES (0, 0, 0, 0)')
    conn.commit()
    conn.close()

# Run DB initialization on startup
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
    """Updates the persistent SQLite tracking metrics safely."""
    try:
        conn = sqlite3.connect("analytics.db", timeout=10)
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
        conn.close()
    except Exception as e:
        print(f"Database write skipped: {e}")
    try:
        conn = sqlite3.connect("analytics.db", timeout=10)
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO stats (total_files, total_bytes, c2pa_destroyed, total_time_ms)
            VALUES (1, ?, ?, ?)
        """, (file_size, 1 if c2pa_found else 0, time_ms))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Database write skipped: {e}")
    """Updates the persistent SQLite tracking metrics."""
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE stats SET
        total_files = total_files + 1,
        total_bytes = total_bytes + ?,
        c2pa_destroyed = c2pa_destroyed + ?,
        total_time_ms = total_time_ms + ?
        WHERE id = 1
    ''', (file_size, 1 if c2pa_found else 0, time_ms));
    conn.commit()
    conn.close()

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

# --- CORE ENDPOINTS ---


@app.post("/api/check")
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Scans the image using raw binary analysis to prevent Rust-engine crashes."""
    image_bytes = await file.read()

    # Pure Python binary scan (zero risk of server crashes)
    has_jumbf = b"JUMBF" in image_bytes
    has_c2pa = b"c2pa" in image_bytes

    if has_jumbf or has_c2pa:
        return JSONResponse(
            status_code=200,
            content={
                "detected": True,
                "message": "⚠️ C2PA MANIFEST DETECTED",
                "details": "Cryptographic provenance headers (JUMBF/C2PA) were found in the binary stream.",
                "manifest": {
                    "Scan Method": "Deep Binary Byte Search",
                    "JUMBF Header Status": "Present" if has_jumbf else "Missing",
                    "C2PA Header Status": "Present" if has_c2pa else "Missing",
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
    """Scans the image using the official C2PA library and extracts the JSON manifest."""
    image_bytes = await file.read()

    # We must save the bytes temporarily because c2pa requires a file path
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_img:
        temp_img.write(image_bytes)
        temp_path = temp_img.name

    try:
        # Initialize the Rust-backed reader
        reader = c2pa.Reader(temp_path)
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)

        os.remove(temp_path)
        return JSONResponse(
            status_code=200,
            content={
                "detected": True,
                "message": "⚠️ C2PA MANIFEST DETECTED",
                "details": "Cryptographic provenance data was found.",
                "manifest": manifest_data
            }
        )

    except Exception as e:
        # If the library crashes (e.g. no C2PA data, corrupt file, Rust panic)
        print(f"--- C2PA ENGINE ERROR ---: {str(e)}")
        os.remove(temp_path)

        # We must return a 200 OK so the frontend doesn't crash,
        # but we pass the "detected: False" flag so the UI knows it is clean.
        return JSONResponse(
            status_code=200,
            content={
                "detected": False,
                "message": "✅ NO C2PA DATA FOUND",
                "details": "This file is clean. No cryptographic provenance manifests were detected.",
                "manifest": None
            }
        )
    if c2pa is None:
        return JSONResponse(
            status_code=503,
            content={
                "detected": False,
                "message": "C2PA reader is not installed",
                "details": "Install the c2pa Python package to inspect manifests. Sanitizing still works without it.",
                "manifest": None,
            },
        )

    image_bytes = await file.read()
    c2pa_signature_found = b"c2pa" in image_bytes.lower() or b"JUMBF" in image_bytes
    original_ext = os.path.splitext(file.filename or "")[1].lower()
    suffix = original_ext if original_ext in {".jpg", ".jpeg", ".png", ".webp"} else ".bin"
    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_img:
            temp_img.write(image_bytes)
            temp_path = temp_img.name

        reader = c2pa.Reader(temp_path)
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)

        return JSONResponse({
            "detected": True,
            "message": "C2PA MANIFEST DETECTED",
            "details": "Cryptographic provenance data was found and parsed.",
            "manifest": manifest_data
        })

    except Exception as e:
        if c2pa_signature_found:
            return JSONResponse({
                "detected": True,
                "message": "C2PA SIGNATURE DETECTED",
                "details": f"C2PA/JUMBF bytes were found, but the manifest parser could not read this file: {str(e)}",
                "manifest": None
            })

        return JSONResponse({
            "detected": False,
            "message": "NO C2PA DATA FOUND",
            "details": "No C2PA/JUMBF signatures or readable manifests were detected.",
            "manifest": None
        })

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/sanitize")
def sanitize_media(file: UploadFile = File(...)):
    start_time = time.time()

    # Synchronous read prevents Event Loop blocking
    image_bytes = file.file.read()
    file_size = len(image_bytes)

    c2pa_found = b"JUMBF" in image_bytes or b"c2pa" in image_bytes

    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if img is None:
        return Response(status_code=400, content="Invalid Image")

    # --- RENDER OOM MEMORY PROTECTION ---
    # Downscales the image before heavy math so the server doesn't crash
    max_dim = 800
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    # 3. FFT Phase Shift Logic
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
    start_time = time.time()
    image_bytes = await file.read()
    file_size = len(image_bytes)

    # 1. Check if C2PA existed before stripping it (for analytics)
    c2pa_found = b"JUMBF" in image_bytes or b"c2pa" in image_bytes

    # 2. Decode image safely (strips metadata natively)
    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if img is None:
        return Response(status_code=400, content="Invalid Image")

    # 3. FFT Phase Shift Logic (SynthID Disruption)
    # Split channels
    b, g, r = cv2.split(img)

    # Process Blue channel (common for steganography)
    dft = cv2.dft(np.float32(b), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)

    # Inject Phase Jitter
    magnitude, phase = cv2.cartToPolar(dft_shift[:,:,0], dft_shift[:,:,1])
    phase += (np.random.rand(*phase.shape) - 0.5) * 0.1 # 10% phase noise

    x, y = cv2.polarToCart(magnitude, phase)
    dft_shift[:,:,0] = x
    dft_shift[:,:,1] = y

    # Inverse FFT
    idft_shift = np.fft.ifftshift(dft_shift)
    img_back = cv2.idft(idft_shift)
    img_back = cv2.magnitude(img_back[:,:,0], img_back[:,:,1])
    cv2.normalize(img_back, img_back, 0, 255, cv2.NORM_MINMAX)

    # Merge channels back
    b_clean = np.uint8(img_back)
    img_clean = cv2.merge((b_clean, g, r))

    # 4. Encode to response
    success, encoded_img = cv2.imencode('.png', img_clean)
    if not success:
        return Response(status_code=500, content="Could not encode sanitized image")

    # 5. Log metrics
    time_taken_ms = (time.time() - start_time) * 1000
    update_stats(file_size, c2pa_found, time_taken_ms)

    headers = {
        "Content-Disposition": f'attachment; filename="sanitized_{os.path.splitext(file.filename or "image")[0]}.png"'
    }
    return Response(content=encoded_img.tobytes(), media_type="image/png", headers=headers);


@app.post("/api/sanitize/batch")
async def sanitize_batch(files: List[UploadFile] = File(...)):
    """Processes multiple images in RAM and returns a single ZIP file."""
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

                # Skip invalid files gracefully instead of crashing
                if img is None:
                    print(f"Skipped {file.filename}: Invalid image format.")
                    continue

                # FFT Phase Shift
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

                # Log metrics for dashboard
                update_stats(file_size, c2pa_found, (time.time() - start_time) * 1000)

                # Save to virtual ZIP
                clean_filename = f"sanitized_{file.filename.split('.')[0]}.png"
                zip_file.writestr(clean_filename, encoded_img.tobytes())

        zip_buffer.seek(0)
        return Response(content=zip_buffer.getvalue(), media_type="application/zip")

    except Exception as e:
        print(f"--- BATCH PROCESSING ERROR ---: {str(e)}")
        return Response(status_code=500, content="Internal Server Error during batch processing.")
    """Processes multiple images in RAM and returns a single ZIP file."""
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

            # FFT Phase Shift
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

            # Log metrics for dashboard
            update_stats(file_size, c2pa_found, (time.time() - start_time) * 1000)

            # Save to virtual ZIP
            clean_filename = f"sanitized_{file.filename.split('.')[0]}.png"
            zip_file.writestr(clean_filename, encoded_img.tobytes())

    zip_buffer.seek(0)
    return Response(content=zip_buffer.getvalue(), media_type="application/zip")
app.mount("/", StaticFiles(directory="public", html=True), name="public")
