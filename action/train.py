from ultralytics import YOLO

model = YOLO('yolov8n.pt')  # 预训练
model.train(data='data.yaml', epochs=10, batch=4, device=0, name='motion_train')  # T600 GPU
# TensorBoard: tensorboard --logdir runs/detect/motion_train