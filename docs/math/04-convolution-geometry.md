# 卷积：局部加权和就是离散微分算子

- 代码锚点: `step04/data_augmentation.py`, `step04/transform_demo.py`
- 图: `../figures/05-convolution-geometry.png`

## 原理

二维离散卷积：

```
(I * K)[i,j] = Σ_{u,v} I[i+u, j+v] · K[u,v]
```

Sobel 核近似 `∂/∂x`、`∂/∂y`；梯度幅值 `√(gx²+gy²)` 与边缘方向无关。

## 推导（要点）

- 对图像做一阶差分 `(I[i+1]−I[i−1])/2` 即中心差分；写成 3×3 核就是 `[-1,0,1]` 的外积形式。
- 卷积是线性算子，因此"边缘检测"可以看成在图像上做一次线性投影。
- 归一化（`Normalize`）是逐通道仿射变换 `(x−μ)/σ`，不改变边缘方向，只改变尺度。

## 几何

图：竖直边缘在 ∂x 上强响应、在 ∂y 上接近零；幅值图把两个方向的响应合成为与方向无关的强度。

## 应用

- `data_augmentation.py`：几何/颜色增广；`transform_demo.py`：变换的可见效果。
- patch embedding（Step 03）等价于大步长卷积，所以 ViT 与 CNN 的第一层在几何上是同一类操作。

## 参考

- Stanford CS231n（卷积与边缘检测）: <https://cs231n.stanford.edu/>
- A guide to convolution arithmetic for deep learning: <https://arxiv.org/abs/1603.07285>
- Deep Learning (Goodfellow et al.), 第 9 章: <https://www.deeplearningbook.org/>
