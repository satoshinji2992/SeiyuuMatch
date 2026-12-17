# 邦多利照片排名

线上使用 [dima806 颜值分类 ViT](https://huggingface.co/dima806/attractive_faces_celebs_detection/tree/0fb9cb3b01d325cb25a0a774f41f2e2ba0cedf45)（权重标注 Apache-2.0）。下载该版本的 model.safetensors，使用 CPU 版 PyTorch、torchvision、transformers 4.56.2、safetensors、onnx、onnxruntime 离线导出。不要把用户原图、特征或逐人得分放进 Git。

```sh
python beauty_rank/export_vit.py /path/to/model.safetensors beauty_rank/beauty-int8.onnx
```

线上只需原有 OpenCV、NumPy、ONNX Runtime 和导出的权重。首次推理时加载。权重缺失会停用排名，补齐后重启服务。设置 BEAUTY_RANK_ENABLED=0 可以关闭。初始 INT8 文件 SHA256 为 7fb14d4ab1b61e9d739611eafb7d039e03753af0fe59e68cff9cb4dbcac7b87c。

2026-12-18 基准使用筛选后的邦多利历史人脸，包括双选。按照片中每张脸计数，含重复上传。男性外观 1882、女性外观 750、待定 290。沿用既有 genderage，男性模型值不低于 0.7 对比男性样本，不高于 0.3 对比女性样本，中间值对比全部 2922 个样本。采用第 0 类与第 1 类的 logit 差，按 0.01 分桶。将本次样本计入，按不低于本次得分的样本占比显示前 X%，同分并列。队列结果含排名，长期历史 JSONL 不写入排名。样本选择、角度和训练集偏好都会影响结果，无法代表真实粉丝群体。

重建时准备经筛选的 CSV（编号、作品、外观），以及同编号的 224×224 五点对齐 PNG。仅当更换模型或刷新基准时执行，并检查直方图以及测试的基准人数。

```sh
python -m beauty_rank.prepare /path/to/manifest.csv /path/to/crops
python -m unittest beauty_rank.test_rank
```
