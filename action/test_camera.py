import cv2

cap = cv2.VideoCapture(2)  # USB摄像头
print(f"摄像头打开状态: {cap.isOpened()}")

if cap.isOpened():
    ret, frame = cap.read()
    if ret:
        print(f"帧尺寸: {frame.shape} (高x宽x通道)")
        print("摄像头正常！按q退出")
        cv2.imshow("Camera Test", frame)
        cv2.waitKey(0)
    else:
        print("❌ 读不到帧！摄像头有问题")
else:
    print("❌ 摄像头打不开！")

cap.release()
cv2.destroyAllWindows()