# Place trained YOLO weights in this directory.
# Supported filenames:
#   - drawing_yolo.pt (default)
#   - best.pt
#   - custom_yolo.pt (configure via YOLO_MODEL_PATH environment variable)
# If no weights file is present, the service automatically falls back to yolov8n.pt
# to ensure high availability and seamless health checks.
