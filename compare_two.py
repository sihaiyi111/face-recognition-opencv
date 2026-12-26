#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compare_two.py —— 最小示例：判断两张照片里是不是同一个人。

核心逻辑只有 4 行：检测人脸 -> 提特征 -> 算距离 -> 和阈值比。
不需要训练任何模型，阈值是预训练模型自带的经验值。

用法：
    python compare_two.py 照片1.jpg 照片2.jpg
"""

import sys

from face_app import make_backend, imread


def face_vector(backend, path: str):
    """检测图中最大的一张脸，返回它的特征向量。"""
    img = imread(path)
    if img is None:
        raise SystemExit(f"打不开图片：{path}")
    faces = backend.detect(img)
    if not faces:
        raise SystemExit(f"没检测到人脸：{path}")
    return backend.embed(img, faces[0])


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2

    backend = make_backend("auto")            # 有 SFace 模型就用它，否则用 LBPH
    v1 = face_vector(backend, sys.argv[1])
    v2 = face_vector(backend, sys.argv[2])
    distance = float(backend.distance(v1, v2[None])[0])

    same = distance <= backend.threshold
    print(f"后端：{backend.label}")
    print(f"距离：{distance:.4f}    阈值：{backend.threshold}")
    print("结论：同一个人 ✅" if same else "结论：不是同一个人 ❌")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
