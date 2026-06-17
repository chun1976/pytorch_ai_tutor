# pip install torch torchvision tensorboard  # 如果已安装可跳过
from __future__ import annotations

from config import Config
from datamanager import MNISTDataManager
from train import ViTTrainer
from model import VisionTransformer
import argparse
from typing import Any


# ------------------- 5. 主程序 + 命令行参数解析 -------------------
def parse_args() -> Any:
    # 创建默认配置实例以获取默认值
    default_config = Config()

    parser = argparse.ArgumentParser(description="Vision Transformer on MNIST - 实验调参版")
    parser.add_argument('--batch-size', type=int, default=default_config.batch_size, help=f'训练批大小 (默认: {default_config.batch_size})')
    parser.add_argument('--test-batch-size', type=int, default=default_config.test_batch_size, help=f'测试批大小 (默认: {default_config.test_batch_size})')
    parser.add_argument('--epochs', type=int, default=default_config.epochs, help=f'训练轮数 (默认: {default_config.epochs})')
    parser.add_argument('--lr', type=float, default=default_config.lr, help=f'学习率 (默认: {default_config.lr})')
    parser.add_argument('--patch-size', type=int, default=default_config.patch_size, help=f'图像切片大小 (MNIST 28x28) (默认: {default_config.patch_size})')
    parser.add_argument('--d-model', type=int, default=default_config.d_model, help=f'模型维度 (默认: {default_config.d_model})')
    parser.add_argument('--num-heads', type=int, default=default_config.num_heads, help=f'注意力头数 (默认: {default_config.num_heads})')
    parser.add_argument('--num-layers', type=int, default=default_config.num_layers, help=f'Transformer 层数 (默认: {default_config.num_layers})')
    parser.add_argument('--dropout', type=float, default=default_config.dropout, help=f'Dropout 比率 (默认: {default_config.dropout})')

    return parser.parse_args()


def main() -> None:
    # 解析命令行参数
    args = parse_args()

    # 使用 vars() 将命令行参数转换为字典并更新配置
    config = Config()
    args_dict = vars(args)
    for key, value in args_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)

    config.print_info()

    # 数据
    data_manager = MNISTDataManager(config)
    train_loader, test_loader = data_manager.get_loaders()

    # 模型
    model = VisionTransformer(
        patch_size=config.patch_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout
    )

    # 训练
    trainer = ViTTrainer(model, train_loader, test_loader, config)
    trainer.run()

    print("\nStep 6 - 带命令行参数版本完成！")
    print("下次可以直接这样运行不同实验：")
    print("python this_script.py --epochs 10 --lr 5e-4 --d-model 256 --num-layers 4")


if __name__ == "__main__":
    main()