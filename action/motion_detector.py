# motion_detector.py
# 最后更新：Step 9 前最终实用版（2025/2026）
import time
import os
import locale
import cv2
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from ultralytics import YOLO

class MotionDetector:
    def __init__(
        self,
        video_source=0,               # 0=USB摄像头, 'rtsp://...'=网络流, 'video.mp4'=文件
        mode='yolo',                  # 'frame_diff' / 'yolo' / 'yolo_custom'
        device='cuda' if torch.cuda.is_available() else 'cpu',
        log_dir='runs/motion_detector',
        checkpoint_dir='checkpoints',
        yolo_model_path='yolov8n.pt', # 预训练模型路径，或自定义训练后的 best.pt
        motion_threshold=0.08,        # 帧差法阈值
        display=True                  # 是否实时显示窗口
    ):
        self.video_source = video_source
        self.mode = mode.lower()
        self.device = torch.device(device)
        self.motion_threshold = motion_threshold
        self.display = display
        
        # 初始化视频捕获
        self.cap = cv2.VideoCapture(video_source)
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开视频源: {video_source}")
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=log_dir)
        self.frame_count = 0
        self.fps_timer = time.time()
        
        # 上一帧（用于帧差法）
        self.prev_frame = None
        
        # YOLO 模型
        self.model = None
        if 'yolo' in self.mode:
            print(f"加载 YOLO 模型: {yolo_model_path} ...")
            self.model = YOLO(yolo_model_path)
            self.model.to(self.device)
        
        # checkpoint 目录
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        self.load_checkpoint()

    def normalize_frame(self, frame):
        """将 BGR numpy 图像转为归一化后的 CHW tensor"""
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float().to(self.device) / 255.0
        
        # Z-Score 归一化（per-channel）
        mean = tensor.mean(dim=[1,2], keepdim=True)
        std = tensor.std(dim=[1,2], keepdim=True)
        norm = (tensor - mean) / (std + 1e-6)
        return norm

    def detect_frame_diff(self, norm_frame):
        """传统帧差法检测运动"""
        if self.prev_frame is None:
            self.prev_frame = norm_frame
            return 0.0, False
        
        diff = torch.abs(norm_frame - self.prev_frame)
        motion_score = diff.mean().item()
        
        has_motion = motion_score > self.motion_threshold
        
        self.prev_frame = norm_frame
        return motion_score, has_motion

    def detect_yolo(self, frame_bgr):
        """使用 YOLO 进行物体检测"""
        if self.model is None:
            return 0, False
        
        results = self.model(frame_bgr, verbose=False)
        
        # 统计检测到的目标数量（可以根据 classes 进一步过滤）
        num_detections = len(results[0].boxes)
        has_motion = num_detections > 0
        
        return num_detections, has_motion

    def process(self):
        """主处理循环 - 单帧处理"""
        ret, frame = self.cap.read()
        if not ret:
            print("视频流结束或读取失败")
            return False

        self.frame_count += 1
        
        # 计算实时 FPS（每30帧更新一次）
        if self.frame_count % 30 == 0:
            fps = 30 / (time.time() - self.fps_timer)
            self.fps_timer = time.time()
            self.writer.add_scalar('Performance/FPS', fps, self.frame_count)

        # 归一化（主要给帧差法用）
        norm_tensor = self.normalize_frame(frame)

        motion_score = 0.0
        has_motion = False
        detections = 0
        annotated_frame = frame.copy()  # 默认使用原始帧

        # 根据模式选择检测方式
        if self.mode == 'frame_diff':
            motion_score, has_motion = self.detect_frame_diff(norm_tensor)
            self.writer.add_scalar('Motion/FrameDiff_Score', motion_score, self.frame_count)
        
        elif 'yolo' in self.mode and self.model is not None:
            # 调用检测并获取完整 results 对象
            results = self.model(frame, verbose=False)           # ← 这里产生 results
            detections = len(results[0].boxes)
            has_motion = detections > 0
            
            # 用 YOLO 自带的 plot() 方法画框（返回带标注的 numpy 图像）
            annotated_frame = results[0].plot()                   # ← 现在 results 存在，可以安全使用
            
            self.writer.add_scalar('Motion/YOLO_Detections', detections, self.frame_count)
            motion_score = detections  # 用于统一日志

        # 统一记录运动事件
        if has_motion:
            print(f"[{self.frame_count:6d}] 检测到运动！  score/dets = {motion_score:.3f}  mode={self.mode}")

        self.writer.add_scalar('Motion/HasMotion', int(has_motion), self.frame_count)

        # 显示（可选）
        if self.display:
            status = "MOTION" if has_motion else "静止"
            color = (0, 0, 255) if has_motion else (0, 255, 0)
            
            # 在最终显示的画面上打字（无论哪种模式）
            cv2.putText(annotated_frame, f"{status}  {motion_score:.3f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            
            cv2.imshow('Motion Detector - Osmo Action 4', annotated_frame)

        return True

    def run(self):
        """持续运行直到手动停止"""
        print(f"开始检测... 模式: {self.mode}  |  按 'q' 退出")
        try:
            while True:
                if not self.process():
                    break
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:
            self.save_checkpoint()
            self.release()

    def save_checkpoint(self):
        state = {
            'frame_count': self.frame_count,
            'mode': self.mode,
            'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
        }
        path = os.path.join(self.checkpoint_dir, 'motion_detector_latest.pt')
        torch.save(state, path)
        print(f"Checkpoint 已保存: {path}")

    def load_checkpoint(self):
        path = os.path.join(self.checkpoint_dir, 'motion_detector_latest.pt')
        if os.path.exists(path):
            state = torch.load(path, map_location='cpu')
            self.frame_count = state.get('frame_count', 0)
            print(f"从 checkpoint 恢复: frame_count = {self.frame_count}")

    def release(self):
        self.cap.release()
        if self.display:
            cv2.destroyAllWindows()
        self.writer.close()
        print("资源已释放")


# ===================== 使用示例 =====================
if __name__ == "__main__":
    # 强制使用 POSIX C locale，避免 collation 警告
    os.environ["LC_ALL"] = "C"
    os.environ["LANG"] = "C"
    locale.setlocale(locale.LC_ALL, "C")  # 尝试设置（可能失败但无害）
    # 推荐几种常用启动方式，根据需要修改
    
    # 方式1：使用帧差法（最轻量）
    # detector = MotionDetector(video_source=0, mode='frame_diff', display=True)

    # 方式2：使用预训练 YOLOv8 nano（推荐初次测试）
    detector = MotionDetector(
        video_source=0,                     # 改成你的 RTSP 地址或视频文件
        mode='yolo',
        yolo_model_path='yolov8n.pt',       # 或你后续训练好的 best.pt
        display=False
    )

    # 方式3：使用自定义训练好的模型（Step 9 之后）
    # detector = MotionDetector(
    #     video_source='rtsp://192.168.x.x:8554/live',
    #     mode='yolo_custom',
    #     yolo_model_path='runs/detect/train/weights/best.pt',
    #     display=True
    # )

    detector.run()