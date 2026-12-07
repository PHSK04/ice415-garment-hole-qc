"""
เทรนทุกโมเดลในการทดลอง QC เสื้อเต็มตัว ด้วยค่าตั้งเดียวกันทุกตัว (ต่างกันแค่โมเดล / ขนาดภาพ / น้ำหนักเริ่มต้น)

    .venv/bin/python training/qc_train.py                 # ทุกการทดลองที่ยังไม่เสร็จ
    .venv/bin/python training/qc_train.py E2 E5           # เฉพาะที่ระบุ
    EPOCHS=2 .venv/bin/python training/qc_train.py E2     # จับเวลา (ไม่บันทึกเป็นผลจริง)

ข้อมูล: training/work/qc/dataset (แบ่งตามตัวเสื้อ, training/qc_make_dataset.py)
ผล: training/work/qc/runs/<ชื่อ>/  (results.csv, weights/best.pt, กราฟของ Ultralytics) + training/work/qc/train_log.json
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "training" / "work" / "qc"
DATA = QC / "dataset" / "data.yaml"
R4 = ROOT / "training" / "work" / "round4" / "best.pt"

# ชื่อ: (น้ำหนักเริ่มต้น, ขนาดภาพ, batch, คำอธิบาย)
# เทรนที่ 1280 ตรงๆ ไม่ได้บนเครื่องนี้ (M1 Pro 16 GB): YOLO11n · 1280 · batch 8 ใช้หน่วยความจำ 11 GB, swap เต็ม,
# วัดได้ ~60 s ต่อ batch (≈ 45 ชม. ต่อ 100 epoch) → ใช้ "ตัดภาพ 1280 เป็นชิ้น 640" (E7) แทน ได้รายละเอียดเท่า 1280
EXPERIMENTS = {
    "E1": ("yolov8n.pt", 640, 16, "YOLOv8n · 640"),
    "E2": ("yolo11n.pt", 640, 16, "YOLO11n · 640"),
    "E3": ("yolo26n.pt", 640, 16, "YOLO26n · 640"),
    "E4": ("yolov8s.pt", 640, 16, "YOLOv8s · 640"),
    "E5": ("yolo11s.pt", 640, 16, "YOLO11s · 640"),
    "E6": ("yolo26s.pt", 640, 16, "YOLO26s · 640"),
    "E7": ("yolo11n.pt", 640, 16, "YOLO11n · ชิ้น 640 จากภาพ 1280 (tiling)"),
    "E9": (str(R4), 640, 16, "YOLO11n · 640 · เริ่มจากโมเดลรอบ 4 (ภาพผ้าระยะใกล้)"),
}
TILED = {"E7"}                       # เทรนบนชิ้นภาพ (training/qc_tiles.py) และทำนายแบบเลื่อนหน้าต่าง
TILE_EPOCHS = 40                     # ชิ้นภาพ ≈ 6 เท่าของจำนวนภาพ → 40 epoch ≈ จำนวนรอบอัปเดตใกล้เคียง 100 epoch ของภาพเต็ม
COMMON = dict(epochs=int(os.environ.get("EPOCHS", 100)), patience=30, seed=0, deterministic=True, workers=2,
              degrees=10, flipud=0.5, fliplr=0.5, hsv_v=0.4, cache="ram", plots=True, exist_ok=True)


def main(names):
    import torch
    from ultralytics import YOLO
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    log_p = QC / "train_log.json"
    log = json.loads(log_p.read_text()) if log_p.exists() else {}
    timing = COMMON["epochs"] < 10
    for n in names:
        w, imgsz, batch, desc = EXPERIMENTS[n]
        run = f"{n}_time" if timing else n
        if not timing and (QC / "runs" / n / "weights" / "best.pt").exists() and n in log:
            print(f"{n} เสร็จแล้ว ข้าม", flush=True); continue
        print(f"=== {n}: {desc} ===", flush=True)
        t0 = time.time()
        m = YOLO(w)
        kw = dict(COMMON)
        data = DATA
        if n in TILED:
            data = QC / "dataset_tiles" / "data.yaml"
            if not timing:
                kw["epochs"] = TILE_EPOCHS
        m.train(data=str(data), imgsz=imgsz, batch=batch, device=dev, project=str(QC / "runs"), name=run, **kw)
        sec = time.time() - t0
        info = dict(desc=desc, weights=Path(w).name, imgsz=imgsz, batch=batch, device=dev, seconds=round(sec, 1),
                    epochs_set=kw["epochs"], data=str(Path(data).parent.name),
                    params=sum(p.numel() for p in m.model.parameters()))
        print(f"{n} ใช้เวลา {sec / 60:.1f} นาที", flush=True)
        if not timing:
            log[n] = info; log_p.write_text(json.dumps(log, ensure_ascii=False, indent=1))
        else:
            print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(EXPERIMENTS))
