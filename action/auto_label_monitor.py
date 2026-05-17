import os
import time
from pathlib import Path
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from ultralytics import YOLO
import supervision as sv

class AutoLabelHandler(FileSystemEventHandler):
    def __init__(self, raw_dir="raw_images", auto_dir="auto_labels", model_path="yolov8n.pt"):
        self.raw_dir = Path(raw_dir).resolve()
        self.auto_dir = Path(auto_dir).resolve()
        self.model = YOLO(model_path)
        self.auto_dir.mkdir(exist_ok=True)
        print(f"监控目录: {self.raw_dir}")
        print(f"自动标签输出: {self.auto_dir}")
        print("YOLOv8n 加载完成，等待新图片...")

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            print(f"检测到新图片: {path}")
            self.process_image(path)

    def process_image(self, img_path):
        try:
            results = self.model(img_path, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(results)

            # 只保留 person 类 (class_id=0)
            person_mask = detections.class_id == 0
            if not person_mask.any():
                print(f"  → 无 person 检测到，跳过")
                return

            detections = detections[person_mask]

            # 保存 YOLO txt 格式
            txt_path = self.auto_dir / f"{img_path.stem}.txt"
            with open(txt_path, 'w') as f:
                for xyxy, conf, cls in zip(detections.xyxy, detections.confidence, detections.class_id):
                    # 转换为 YOLO 中心坐标 + w h（归一化）
                    x_center = (xyxy[0] + xyxy[2]) / 2 / results.orig_shape[1]
                    y_center = (xyxy[1] + xyxy[3]) / 2 / results.orig_shape[0]
                    width = (xyxy[2] - xyxy[0]) / results.orig_shape[1]
                    height = (xyxy[3] - xyxy[1]) / results.orig_shape[0]
                    f.write(f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            print(f"  → 自动初标完成: {txt_path} （{len(detections)} 个 person）")

        except Exception as e:
            print(f"处理失败 {img_path}: {e}")

def start_monitoring():
    raw_path = "raw_images"
    event_handler = AutoLabelHandler(raw_dir=raw_path)
    observer = Observer()
    observer.schedule(event_handler, path=raw_path, recursive=False)
    observer.start()
    print("监控已启动... 按 Ctrl+C 退出")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()

if __name__ == "__main__":
    start_monitoring()