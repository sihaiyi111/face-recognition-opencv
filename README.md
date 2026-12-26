# OpenCV 人脸识别

用 YuNet 检测人脸、SFace 提取特征，支持照片录入、图片识别和摄像头识别。另有 Haar + LBP 后端，可以不下载模型运行。

![识别示例](demo_result.jpg)

## 运行

在仓库目录安装依赖，再下载 YuNet 和 SFace 模型（约 39 MB）：

```powershell
python -m pip install -r requirements.txt
python face_app.py download
```

录入照片后即可识别：

```powershell
python face_app.py enroll --name 张三 --src "C:\photos\zhangsan"
python face_app.py recognize --image "C:\photos\group.jpg" --out output
python face_app.py camera
```

每个人的照片放在单独的目录里。录入时会自动建库；手动调整 `faces/` 后，运行 `python face_app.py train` 更新特征库。这里的 `train` 只提取、保存特征，不更新预训练模型参数。

摄像头默认编号为 0，可以用 `--camera 1` 切换，按 Esc 或 q 退出。

只比较两张照片：

```powershell
python compare_two.py photo1.jpg photo2.jpg
```

两张图都取面积最大的人脸。脚本返回码为 0 表示匹配，1 表示不匹配。

## 后端与阈值

默认 `--backend auto`：模型可用时使用 SFace，否则退回 LBP。需要固定后端时，在子命令后加 `--backend sface` 或 `--backend lbph`。

| 后端 | 检测 / 特征 | 默认距离阈值 |
| --- | --- | --- |
| sface | YuNet / SFace | 0.637 |
| lbph | Haar / 分块 LBP 直方图 | 0.20 |

距离越小越相似。识别时先找最近的特征，再按阈值判断，超出阈值显示“未知”。阈值可以直接调整，无需重新建库：

```powershell
python face_app.py recognize --dir photos --threshold 0.55
```

调小阈值会更严格，调大则更容易匹配。LBP 对光照和角度变化比较敏感，两种后端的距离不能直接比较。输出中的“可信度”是按距离换算的分数，不是概率。

## 其他命令

```powershell
python face_app.py list
python face_app.py check --image photo.jpg
python face_app.py recognize --dir photos --out output --json
python face_app.py remove --name 张三
```

`remove` 会删除该人的录入照片并重建特征库。`enroll --force` 会清空该人已有照片后重新录入。完整参数见各子命令的 `--help`。

## 文件

- `face_app.py`：命令行入口、检测、特征提取和比对。
- `compare_two.py`：两张照片的比对示例。
- `faces/`：录入照片，每人一个文件夹。
- `model/`：生成的特征库。
- `models/`：下载的 ONNX 模型。
- `output/`：标注图和 JSON 结果。

后四个目录已加入 `.gitignore`，仓库只保留示例结果图。

## 使用限制

项目面向 Windows，依赖 OpenCV、NumPy 和 Pillow；Pillow 用于绘制中文标签。摄像头无法打开时，检查 Windows 相机权限或更换编号。

没有活体检测，也没有系统评估不同拍摄条件下的识别准确率。示例图只用于展示输出效果，不能据此判断实际部署效果。
