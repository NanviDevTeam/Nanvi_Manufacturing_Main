"""Isolated subprocess worker for RapidOCR inference so ONNX Runtime memory is 100% reclaimed on exit."""
import json
import os
import sys
from pathlib import Path

os.environ["ORT_DISABLE_CPU_ARENA"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ONNXRUNTIME_DISABLE_GPU"] = "1"
os.environ["ORT_LOG_LEVEL"] = "3"
os.environ["ORT_LOGGING_LEVEL"] = "3"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NANVI_INPROCESS_OCR"] = "1"


def main():
    if len(sys.argv) < 4:
        raise SystemExit("Usage: ocr_worker.py <mode:full|zone> <img_path> <out_json_path>")
    mode, img_path, out_json = sys.argv[1], sys.argv[2], sys.argv[3]

    # Ensure nanvi_drawing_to_3d root is on sys.path
    root = str(Path(__file__).resolve().parent.parent.parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    import cv2
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        Path(out_json).write_text("[]", encoding="utf-8")
        return

    if mode == "full":
        from app.modules.drawing_to_3d import ocr
        words = ocr._rapid_extract_inprocess(gray)
        Path(out_json).write_text(json.dumps(words), encoding="utf-8")
    elif mode == "zone":
        from rapidocr_onnxruntime import RapidOCR
        engine = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        res, _ = engine(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), use_cls=False)
        out = [
            [[[float(p[0]), float(p[1])] for p in poly], str(txt), float(conf)]
            for poly, txt, conf in (res or [])
        ]
        Path(out_json).write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
