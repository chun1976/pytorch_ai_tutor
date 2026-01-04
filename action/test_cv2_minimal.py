import cv2
import numpy as np

print("测试开始 - OpenCV 版本:", cv2.__version__)

# 创建一个红色方块
img = np.full((480, 640, 3), (0, 0, 255), dtype=np.uint8)

cv2.namedWindow("Minimal Test Window", cv2.WINDOW_NORMAL)
cv2.imshow("Minimal Test Window", img)

print("窗口已创建！请查看桌面是否有新窗口出现。")
print("按任意键或点击窗口关闭...")

cv2.waitKey(0)  # 无限等待，直到按键
cv2.destroyAllWindows()

print("测试结束")