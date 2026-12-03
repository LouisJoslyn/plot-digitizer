#!/bin/sh
# Fetch the English/digits OCR recognition model (PP-OCRv4 mobile, ONNX, 7.7 MB)
# from RapidOCR's model repository. Without it the digitizer falls back to the
# Chinese+Latin model bundled with rapidocr-onnxruntime.
set -e
cd "$(dirname "$0")/../models"
curl -fsSL -o en_PP-OCRv4_rec_mobile.onnx \
  https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/master/onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx
echo "e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318  en_PP-OCRv4_rec_mobile.onnx" | shasum -a 256 -c
