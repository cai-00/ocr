from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
import uvicorn
import io
import os
import json
import time

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

ocr = PaddleOCR(use_angle_cls=True, lang="ch", det_e2e=False)

SAVE_DIR = "D:/ocr/results"
os.makedirs(SAVE_DIR, exist_ok=True)

@app.post("/ocr")
async def ocr_api(file: UploadFile = File(...)):
    img_bytes = await file.read()

    # ---------------------------
    # 使用原图文件名来命名 JSON
    # ---------------------------
    raw_name = os.path.splitext(file.filename)[0]
    safe_name = "".join(c for c in raw_name if c.isalnum() or c in "_-")
    if not safe_name:
        safe_name = "ocr_output"
    filename = safe_name + ".json"
    save_path = os.path.join(SAVE_DIR, filename)

    # OCR
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = np.array(img)

    start = time.time()
    result = ocr.ocr(img, cls=True)
    elapsed = round(time.time() - start, 3)

    # 保存 JSON 文件
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(
            {"result": result, "time": elapsed},
            f,
            indent=2,
            ensure_ascii=False
        )

    # 返回结果给前端（不会触发下载）
    return {
        "result": result,
        "time": elapsed,
        "saved_to": save_path,
        "filename": filename
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
