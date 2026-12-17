# 女声优吃颜值排名

线上使用 [dima806 颜值分类 ViT](https://huggingface.co/dima806/attractive_faces_celebs_detection/tree/0fb9cb3b01d325cb25a0a774f41f2e2ba0cedf45)（权重标注 Apache-2.0）。下载该版本的 model.safetensors，使用 CPU 版 PyTorch、torchvision、transformers 4.56.2、safetensors、onnx、onnxruntime 离线导出。不要把用户原图、特征或逐人得分放进 Git。

```sh
python beauty_rank/export_vit.py /path/to/model.safetensors beauty_rank/beauty-int8.onnx
```

线上只需原有 OpenCV、NumPy、ONNX Runtime 和导出的权重。首次推理时加载。权重缺失会停用排名，补齐后重启服务。设置 BEAUTY_RANK_ENABLED=0 可以关闭。初始 INT8 文件 SHA256 为 7fb14d4ab1b61e9d739611eafb7d039e03753af0fe59e68cff9cb4dbcac7b87c。

2026-12-18 基准使用所有企划筛选后的 3,413 张人脸。每个人脸编号计一次，双选不重复，重复上传仍分别计入。排名不推断性别，不按企划或性别分组。采用第 0 类与第 1 类的 logit 差，按 0.01 分桶。将本次样本计入，按不低于本次得分的样本占比显示前 X%，同分并列。队列结果含排名，长期历史 JSONL 不写入排名。样本选择、角度和训练集偏好都会影响结果，无法代表真实粉丝群体。

重建时准备经筛选的 CSV（编号），以及同编号的 224×224 五点对齐 PNG。仅当更换模型或刷新基准时执行，并检查直方图以及测试的基准人数。

```sh
python -m beauty_rank.prepare /path/to/manifest.csv /path/to/crops
python -m unittest beauty_rank.test_rank
```

合照按每张脸单独处理。先在原始识别帧上检查人脸框、检测置信度和对齐后五官区域的局部细节。短边不足 52 像素、检测分低于 0.55 或细节不足时返回 `status: low_quality`，不返回百分位。阈值用于拒绝低质量输入，不能识别所有运动模糊、噪点和遮挡。

在线先用原图关键点对齐，再将每张人脸单独放到 352 像素方图上模拟 JPEG 10 的历史压缩。历史裁剪已经过存档压缩，不重复执行这一步。两条路径进入 ViT 前统一缩至 80×80，做轻度低通滤波再恢复模型输入尺寸。该流程不改变声优匹配、上传文件或历史照片。修改 `normalize_detail` 后需要重建全量直方图，同步发布代码和基准文件。
