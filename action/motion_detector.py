# motion_detector.py
# 最后更新：Step 9 前最终实用版（2025/2026）
import time
import os
import subprocess
import re
import locale
import cv2
import torch
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont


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
        
        # 跟踪上一帧的运动状态
        self.prev_motion_state = False
        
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
    # 新增一个辅助函数：用 PIL 绘制中文
    def put_chinese_text(self,img, text, position=(20, 40), font_size=36, color=(255, 255, 255)):
        """在 OpenCV BGR 图像上绘制中文文字"""
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img_pil)
        
        # 字体路径（按顺序尝试，哪个存在用哪个）
        font_paths = [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",          # 文泉驿黑体
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", # Noto CJK
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"          # 微米黑
        ]
        
        font = None
        for path in font_paths:
            if os.path.exists(path):
                try:
                    font = ImageFont.truetype(path, font_size)
                    break
                except Exception as e:
                    print(f"加载字体 {path} 失败: {e}")
        
        if font is None:
            print("所有中文字体加载失败，使用默认字体（可能无中文）")
            font = ImageFont.load_default()
        
        # 绘制（PIL 用 RGB 颜色，所以反转）
        draw.text(position, text, font=font, fill=color[::-1])
        
        return cv2.cvtColor(np.asarray(img_pil), cv2.COLOR_RGB2BGR)

    def process(self):
        """主处理循环 - 单帧处理"""
        ret, frame = self.cap.read()
        if not ret:
            print("视频流结束或读取失败")
            return False

        self.frame_count += 1
        
        # 计算 FPS（每30帧更新一次）
        if self.frame_count % 30 == 0:
            fps = 30 / (time.time() - self.fps_timer)
            self.fps_timer = time.time()
            self.writer.add_scalar('Performance/FPS', fps, self.frame_count)

        # 归一化（给帧差法用）
        norm_tensor = self.normalize_frame(frame)

        motion_score = 0.0
        has_motion = False
        detections = 0
        annotated_frame = frame.copy()  # 默认用原始帧

        # 根据模式检测
        if self.mode == 'frame_diff':
            motion_score, has_motion = self.detect_frame_diff(norm_tensor)
            self.writer.add_scalar('Motion/FrameDiff_Score', motion_score, self.frame_count)
        
        elif 'yolo' in self.mode and self.model is not None:
            results = self.model(frame, verbose=False)
            detections = len(results[0].boxes)
            has_motion = detections > 0
            
            # YOLO 自带可视化（画框）
            annotated_frame = results[0].plot()
            
            self.writer.add_scalar('Motion/YOLO_Detections', detections, self.frame_count)
            motion_score = detections

        # 记录运动事件（仅当状态改变时输出）
        if has_motion != self.prev_motion_state:
            status = "检测到运动" if has_motion else "恢复静止"
            print(f"[{self.frame_count:6d}] {status}  |  分数/检测数: {motion_score:.3f}  |  模式: {self.mode}")
            self.prev_motion_state = has_motion

        self.writer.add_scalar('Motion/HasMotion', int(has_motion), self.frame_count)

        # 显示窗口部分（关键修复）
        if self.display:
            status = "检测到运动" if has_motion else "静止"
            color = (0, 0, 255) if has_motion else (0, 255, 0)
            
            # 第一帧强制创建窗口
            if self.frame_count == 1:
                cv2.namedWindow('Motion Detector - Osmo Action 4', cv2.WINDOW_NORMAL)
                print("窗口已创建（frame=1）")

            # 用独立函数绘制中文（替换原来的 cv2.putText）
            annotated_frame = self.put_chinese_text(
                annotated_frame,
                f"{status}  分数: {motion_score:.3f}",
                position=(20, 40),
                font_size=36,
                color=color
            )
            
            cv2.imshow('Motion Detector - Osmo Action 4', annotated_frame)
            
            print(f"第 {self.frame_count} 帧 - 已调用 imshow")  # 调试
            
            key = cv2.waitKey(10) & 0xFF
            if key == ord('q') or key == 27:
                return False

        return True
    @classmethod
    def find_osmo_action4_device(self):
        """
        自动查找 Osmo Action 4 的视频设备号
        返回: 设备索引（int），如 2；找不到返回 None
        """
        try:
            # 执行 v4l2-ctl --list-devices
            result = subprocess.run(
                ['v4l2-ctl', '--list-devices'],
                capture_output=True,
                text=True,
                check=True
            )
            output = result.stdout

            # 查找 OsmoAction4 块
            lines = output.splitlines()
            current_device = None
            for line in lines:
                if "OsmoAction4" in line:
                    current_device = line.strip()
                elif current_device and line.strip().startswith("/dev/video"):
                    # 提取 /dev/videoX 中的数字 X
                    match = re.search(r'/dev/video(\d+)', line.strip())
                    if match:
                        device_index = int(match.group(1))
                        print(f"找到 Osmo Action 4 设备: /dev/video{device_index} ({current_device})")
                        return device_index
            
            print("未找到 Osmo Action 4 设备，使用默认 video0")
            return 0

        except FileNotFoundError:
            print("v4l2-ctl 未安装！请运行: sudo apt install v4l-utils")
            return 0
        except Exception as e:
            print(f"查找设备失败: {e}，使用默认 video0")
            return 0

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
    os.environ["QT_QPA_PLATFORM"] = "xcb"
    # 推荐几种常用启动方式，根据需要修改
    
    # 方式1：使用帧差法（最轻量）
    # detector = MotionDetector(video_source=2, mode='frame_diff', display=True)
    video_source = MotionDetector.find_osmo_action4_device()
    print("video_source={0}",video_source)
    # 方式2：使用预训练 YOLOv8 nano（推荐初次测试）
    detector = MotionDetector(
        video_source=video_source,                     # 改成你的 RTSP 地址或视频文件
        mode='yolo',
        yolo_model_path='yolov8n.pt',       # 或你后续训练好的 best.pt
        display=True
    )

    # 方式3：使用自定义训练好的模型（Step 9 之后）
    # detector = MotionDetector(
    #     video_source=2,
    #     mode='yolo_custom',
    #     yolo_model_path='runs/detect/train/weights/best.pt',
    #     display=True
    # )

    detector.run()