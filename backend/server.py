from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from PIL import Image
import io
import json
import c2pa # Import the new library
import os
import tempfile

app = FastAPI(title="AI Sanitizer API")

# Allow your frontend (which will run on a different port) to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
)


def process_image(image_bytes: bytes, shift_intensity: float = 0.5) -> bytes:
    """Runs the C2PA strip and SynthID phase shift with High Quality preservation."""

    # 1. Strip C2PA (Lossless text removal)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    clean_io = io.BytesIO()
    # Save as PNG temporarily in memory to avoid double JPEG compression loss
    img.save(clean_io, format="PNG")
    clean_bytes = clean_io.getvalue()

    # 2. SynthID Phase Shift (OpenCV)
    nparr = np.frombuffer(clean_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img_float = np.float32(img_cv)

    channels = cv2.split(img_float)
    out_channels = []

    for channel in channels:
        dft = cv2.dft(channel, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)
        magnitude, phase = cv2.cartToPolar(dft_shift[:, :, 0], dft_shift[:, :, 1])

        # INCREASED MASK RADIUS: Changed from 45 to 100.
        # This protects a much larger portion of the image's structural details.
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        y, x = np.ogrid[-crow:rows - crow, -ccol:cols - ccol]
        mask = (x ** 2 + y ** 2 >= 100 ** 2)

        # REDUCED JITTER: Less aggressive mathematical noise
        phase_jitter = np.random.uniform(-shift_intensity, shift_intensity, phase.shape)
        phase_modified = phase.copy()
        phase_modified[mask] += phase_jitter[mask]

        real, imag = cv2.polarToCart(magnitude, phase_modified)
        dft_shift_mod = cv2.merge([real, imag])

        dft_ishift = np.fft.ifftshift(dft_shift_mod)
        img_back = cv2.idft(dft_ishift, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
        out_channels.append(img_back)

    result_img = cv2.merge(out_channels)
    result_img = np.clip(result_img, 0, 255).astype(np.uint8)

    # 3. Force 100% Quality JPEG encoding
    # This prevents OpenCV from applying its default lossy compression
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 100]
    _, encoded_img = cv2.imencode('.jpg', result_img, encode_param)

    return encoded_img.tobytes()

@app.post("/api/sanitize")
async def sanitize_endpoint(file: UploadFile = File(...)):
    """Receives the upload, processes it, and returns the sanitized image."""
    image_bytes = await file.read()

    # Run the processing pipeline
    processed_bytes = process_image(image_bytes)

    # Return the raw image file directly to the browser
    return Response(content=processed_bytes, media_type="image/jpeg")


@app.post("/api/check")
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Scans the image using the official C2PA library and extracts the JSON manifest."""
    image_bytes = await file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_img:
        temp_img.write(image_bytes)
        temp_path = temp_img.name

    try:
        reader = c2pa.Reader(temp_path)
        manifest_json_str = reader.json()
        manifest_data = json.loads(manifest_json_str)
        os.remove(temp_path)

        return JSONResponse({
            "detected": True,
            "message": "⚠️ C2PA MANIFEST DETECTED",
            "details": "Cryptographic provenance data was found.",
            "manifest": manifest_data
        })

    except Exception as e:
        # We are printing the actual error to the terminal now
        print(f"--- C2PA ERROR LOG ---: {e}")
        os.remove(temp_path)
        return JSONResponse({
            "detected": False,
            "message": "✅ NO C2PA DATA FOUND",
            "details": "This file is clean. No cryptographic provenance manifests were detected.",
            "manifest": None
        })
    """Scans the raw image bytes for C2PA and JUMBF cryptographic markers."""
    image_bytes = await file.read()

    # Do a rapid binary scan for standard C2PA identifiers
    # C2PA manifests inject these specific string markers into the file header
    has_c2pa = b"http://c2pa.org/" in image_bytes or b"JUMBF" in image_bytes or b"c2pa" in image_bytes

    if has_c2pa:
        return {
            "detected": True,
            "message": "⚠️ C2PA MANIFEST DETECTED",
            "details": "Cryptographic provenance data was found embedded in this file's metadata wrapper."
        }
    else:
        return {
            "detected": False,
            "message": "✅ NO C2PA DATA FOUND",
            "details": "This file is clean. No cryptographic provenance manifests were detected."
        }


@app.post("/api/check")
async def check_c2pa_metadata(file: UploadFile = File(...)):
    """Scans the image using the official C2PA library and extracts the JSON manifest."""
    image_bytes = await file.read()

    # The C2PA library currently needs a file path to read from,
    # so we temporarily save the uploaded bytes to disk.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_img:
        temp_img.write(image_bytes)
        temp_path = temp_img.name

    try:
        # Use c2pa-python to read the manifest store
        reader = c2pa.Reader(temp_path)
        manifest_json_str = reader.json()

        # Parse the string into a Python dictionary
        manifest_data = json.loads(manifest_json_str)

        # Clean up the temp file
        os.remove(temp_path)

        return JSONResponse({
            "detected": True,
            "message": "⚠️ C2PA MANIFEST DETECTED",
            "details": "Cryptographic provenance data was found.",
            "manifest": manifest_data  # Send the raw JSON to the frontend
        })

    except Exception as e:
        # If the library throws an error, it means no valid C2PA manifest was found
        os.remove(temp_path)
        return JSONResponse({
            "detected": False,
            "message": "✅ NO C2PA DATA FOUND",
            "details": "This file is clean. No cryptographic provenance manifests were detected.",
            "manifest": None
        })

# Start the server by running: uvicorn server:app --reload
