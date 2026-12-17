# 女声优吃颜值排名

使用 [ICCV 2025 FPEM](https://github.com/Estella-LH/FPEM/tree/c2965425247d7bf8b764d27e4483a06fc7a061e5) 的 `pretrained/fpem_srcc_0.9243.pth`。使用 Git LFS 获取实际权重。导出器校验权重的 SHA-256。原图、特征、逐人得分和权重不进入 Git。

## 离线构建

在独立环境中将上述仓库根目录加入 PYTHONPATH。导出用 Python 3.11、PyTorch 2.14、torchvision 0.29、onnx 1.20、openai-clip 1.0.1、facenet-pytorch 2.6、timm 和 einops。若旧版 clip 依赖 pkg_resources.packaging，可以改用 import packaging, packaging.version。输出目录需预先创建，目标文件不能已存在。

```sh
CUDA_VISIBLE_DEVICES="" python beauty_rank/export_fpem.py /path/to/fpem_srcc_0.9243.pth /tmp/build/fpem.onnx
cp /tmp/build/fpem.onnx /tmp/build/fpem.bin beauty_rank/
python -m beauty_rank.prepare /path/to/manifest.csv /path/to/crops
python -m unittest beauty_rank.test_rank
```

上面命令用于离线副本。部署时将代码、fpem.onnx、fpem.bin 和 all_faces.json 放在一起，先在临时目录跑一次实际推理，再整体替换并重启。不要原地覆盖正在映射的权重。服务器只用 ONNX Runtime CPU，已验证 1.23.2。关闭预打包和内存池，允许多个进程映射同一份权重。固定提示词的向量已在导出时计算，线上不运行文本编码器。

## 评分与存档

先逐脸检查检测分、可见脸框和五官区域细节。短边小于 52 像素、检测分低于 0.55 或细节不足时，返回 low_quality，保留声优匹配。五点对齐后的 224×224 RGB 人脸按 0 到 1 输入模型，两个辅助分支的抗锯齿缩放已写入图。每次只处理一张脸。

2026-12-18 基准使用所有企划筛选后的 3,413 张历史人脸。CSV 按编号去重，双选计一次，重复上传分别计入。不按性别或企划分组。按 0.0001 分桶，前 X% 包含本次样本和所有得分不低于它的历史样本。同分并列。历史直方图在更换模型或样本集时重建。

两条识别路径均使用服务器收到的图像评分，另以 JPEG 85 存档，默认长边上限 1280。旧基准来自低画质存档，画质、姿态、光照和样本来源都会影响排名。新上传不会自动加入基准。长期历史记录不保存逐人排名。
