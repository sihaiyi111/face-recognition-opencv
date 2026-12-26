#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
face_app.py —— 一个"不用训练深度模型"的人脸识别小工具（Windows / Python 3.9+）

先回答那个问题：
    人脸识别 = 人脸检测 + 人脸特征 + 特征比对。
    前两步用现成的（预训练）模型，第三步只是算个距离，**都不需要你训练**。
    你要做的只是"录入"：每个人给 1~5 张照片，程序几秒钟把它们算成特征存进库里。
    真正需要训练（或微调）的，是"大规模底库 / 口罩红外 / 活体防伪"这类特殊需求。

两种后端（程序会自动挑能用的那个）：
    sface —— OpenCV 官方预训练模型（YuNet 检测 + SFace 特征，38MB）。
             零训练、精度高、对光照/角度更稳。需要先下载模型。
    lbph  —— 纯 OpenCV 传统算法（Haar 检测 + 分块 LBP 直方图）。
             完全离线、不下载任何东西、可解释；精度一般，适合教学和作业。

常用命令：
    python face_app.py download                       # 下载 sface 模型（走国内镜像）
    python face_app.py enroll --name 张三 --src 照片目录
    python face_app.py train                          # 把 faces/ 的照片建成特征库（秒级）
    python face_app.py recognize --image test.jpg --out output
    python face_app.py recognize --dir 待测文件夹 --json
    python face_app.py camera                         # 摄像头实时识别，Esc 退出
    python face_app.py list
    python face_app.py check --image 你的照片.jpg
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 全局配置
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
FACES_DIR = ROOT / "faces"          # faces/<人名>/*.jpg  录入的照片
MODEL_DIR = ROOT / "model"          # 特征库（"训练"结果）
DNN_DIR = ROOT / "models"           # 预训练 onnx 模型
OUT_DIR = ROOT / "output"

YUNET_ONNX = DNN_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_ONNX = DNN_DIR / "face_recognition_sface_2021dec.onnx"

FACE_SIZE = 200                     # LBPH 后端归一化后的人脸边长
GRID = 8                            # 8x8 个格子，每格一个 LBP 直方图
LBP_BINS = 59                       # 统一模式 LBP：58 种 + 1 个"其他"
MIN_FACE_PX = 60                    # 小于这个尺寸的人脸忽略
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 各后端的默认判定阈值（距离，越小越好；超过就判"未知"）
DEFAULT_THRESHOLD = {"sface": 0.637, "lbph": 0.20}


# ---------------------------------------------------------------------------
# 读写图片：必须能处理中文路径 / 中文文件名
# ---------------------------------------------------------------------------
def imread(path: str | Path) -> np.ndarray | None:
    """读取图片，支持中文路径（Windows 上 cv2.imread 遇到中文路径会返回 None）。"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite(path: str | Path, img: np.ndarray) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def list_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.exists():
        return []
    return sorted(p for p in path.rglob("*") if p.suffix.lower() in IMG_EXTS)


# ---------------------------------------------------------------------------
# 检测结果容器
# ---------------------------------------------------------------------------
def ascii_model_path(path: Path) -> Path:
    """OpenCV 的 ONNX 加载器不支持中文路径：必要时把模型复制到纯英文的临时目录。"""
    if str(path).isascii():
        return path
    import hashlib
    import shutil
    import tempfile

    tag = hashlib.md5(str(path).encode("utf-8")).hexdigest()[:8]
    target = Path(tempfile.gettempdir()) / "face_app_models" / f"{path.stem}_{tag}{path.suffix}"
    try:
        if not target.exists() or target.stat().st_size != path.stat().st_size:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        return target
    except OSError:
        return path


class Detection:
    __slots__ = ("box", "raw")

    def __init__(self, box, raw=None):
        self.box = tuple(int(v) for v in box[:4])
        self.raw = raw          # SFace 后端需要 YuNet 输出的 15 维原始结果（含关键点）

    @property
    def area(self) -> int:
        return self.box[2] * self.box[3]


# ---------------------------------------------------------------------------
# 后端 1：SFace（OpenCV 官方预训练模型，零训练、精度高）
# ---------------------------------------------------------------------------
class SfaceBackend:
    name = "sface"
    label = "SFace 预训练特征（余弦距离，阈值 0.637 ≈ 相似度 0.363）"

    def __init__(self, min_face: int = MIN_FACE_PX):
        if not (YUNET_ONNX.exists() and SFACE_ONNX.exists()):
            raise FileNotFoundError("缺少模型文件，先运行：python face_app.py download")
        self.min_face = int(min_face)
        self.detector = cv2.FaceDetectorYN.create(
            str(ascii_model_path(YUNET_ONNX)), "", (320, 320), 0.85, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(ascii_model_path(SFACE_ONNX)), "")
        self._size: tuple[int, int] | None = None

    @property
    def threshold(self) -> float:
        return DEFAULT_THRESHOLD["sface"]

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
        if self._size != (w, h):
            self.detector.setInputSize((w, h))
            self._size = (w, h)
        try:
            _, faces = self.detector.detect(bgr)
        except cv2.error:
            return []
        if faces is None or len(faces) == 0:
            return []
        dets = [Detection(f[:4], f) for f in faces if min(f[2], f[3]) >= self.min_face]
        dets.sort(key=lambda d: d.area, reverse=True)
        return dets

    def embed(self, bgr: np.ndarray, det: Detection) -> np.ndarray | None:
        try:
            aligned = self.recognizer.alignCrop(bgr, det.raw)
            feat = self.recognizer.feature(aligned).reshape(-1).astype(np.float32)
        except cv2.error:
            return None
        n = float(np.linalg.norm(feat))
        return feat / n if n > 0 else None

    @staticmethod
    def distance(feat: np.ndarray, gallery: np.ndarray) -> np.ndarray:
        """余弦距离 = 1 - 余弦相似度。"""
        return 1.0 - gallery @ feat


# ---------------------------------------------------------------------------
# 后端 2：Haar + LBPH（纯传统算法，零下载、离线可用、可解释）
# ---------------------------------------------------------------------------
_UNIFORM_TABLE: np.ndarray | None = None


def _uniform_table() -> np.ndarray:
    """256 种 LBP 码 -> 58 种统一模式 + 1 个非统一模式（共 59 格）。"""
    global _UNIFORM_TABLE
    if _UNIFORM_TABLE is None:
        table = np.full(256, LBP_BINS - 1, dtype=np.uint8)
        nxt = 0
        for code in range(256):
            bits = [(code >> i) & 1 for i in range(8)]
            transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
            if transitions <= 2:
                table[code] = nxt
                nxt += 1
        _UNIFORM_TABLE = table
    return _UNIFORM_TABLE


_NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]


def _lbp_codes(gray: np.ndarray) -> np.ndarray:
    """LBP 编码图（去掉 1 像素边框）。"""
    g = gray.astype(np.int16)
    inner = g[1:-1, 1:-1]
    codes = np.zeros(inner.shape, dtype=np.uint8)
    for i, (dy, dx) in enumerate(_NEIGHBORS):
        shifted = g[1 + dy:g.shape[0] - 1 + dy, 1 + dx:g.shape[1] - 1 + dx]
        codes |= ((shifted >= inner).astype(np.uint8) << i)
    return _uniform_table()[codes]


def lbph_descriptor(bgr_face: np.ndarray) -> np.ndarray:
    """把人脸切成 8x8 格，每格统计 59 维 LBP 直方图，拼成 3776 维特征。"""
    gray = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (FACE_SIZE, FACE_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)                 # 抗光照
    gray = cv2.GaussianBlur(gray, (3, 3), 0)      # 抗噪
    lbp = _lbp_codes(gray)

    h, w = lbp.shape
    ch, cw = h // GRID, w // GRID
    feats = np.zeros((GRID * GRID, LBP_BINS), dtype=np.float32)
    k = 0
    for gy in range(GRID):
        for gx in range(GRID):
            cell = lbp[gy * ch:(gy + 1) * ch, gx * cw:(gx + 1) * cw]
            hist = np.bincount(cell.ravel(), minlength=LBP_BINS).astype(np.float32)
            feats[k] = hist / (hist.sum() + 1e-7)
            k += 1
    return feats


def chi2_distance(feat: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    """逐格卡方距离再取平均：feat (cells,bins) 对 gallery (N,cells,bins)。

    每格归一化后的直方图，同一个人约 0.1~0.3，不同人约 0.5~1.0，便于设阈值。
    """
    g = gallery.reshape(-1, GRID * GRID, LBP_BINS)
    diff = g - feat[None, ...]
    s = g + feat[None, ...] + 1e-7
    return 0.5 * np.sum(diff * diff / s, axis=(1, 2)) / (GRID * GRID)


def _overlap(a, b) -> tuple[int, float]:
    """返回 (交集面积, 交集 / 较小框面积)。"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0, 0.0
    inter = (x1 - x0) * (y1 - y0)
    smaller = max(1, min(aw * ah, bw * bh))
    return inter, inter / smaller


def merge_boxes(boxes: list[list[int]], thr: float = 0.45) -> list[list[int]]:
    """去掉重复框 / 被大框包住的框：保留面积大的，重叠超过 thr 的小框丢掉。

    不用 cv2.groupRectangles：它在只剩一个结果时会返回空（坑）。
    """
    out: list[list[int]] = []
    for b in sorted(boxes, key=lambda r: r[2] * r[3], reverse=True):
        if all(_overlap(b, o)[1] < thr for o in out):
            out.append(b)
    return out


def skin_ratio(bgr: np.ndarray, box, ratio: float = 0.30) -> float:
    """人脸中心区域的肤色像素比例，用来过滤 Haar 的明显误检。"""
    x, y, w, h = (int(v) for v in box)
    cx, cy = x + w // 2, y + h // 2
    r = max(4, int(min(w, h) * ratio))
    y0, y1 = max(0, cy - r), min(bgr.shape[0], cy + r)
    x0, x1 = max(0, cx - r), min(bgr.shape[1], cx + r)
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = ((ycc[..., 1] > 133) & (ycc[..., 1] < 180)
            & (ycc[..., 2] > 77) & (ycc[..., 2] < 130))
    return float(mask.mean())


class LbphBackend:
    name = "lbph"
    label = "Haar + LBPH 传统算法（卡方距离，阈值 0.20）"

    def __init__(self, min_face: int = MIN_FACE_PX):
        xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(str(xml))
        if self.cascade.empty():
            raise RuntimeError(f"无法加载 Haar 模型：{xml}")
        self.min_face = int(min_face)

    @property
    def threshold(self) -> float:
        return DEFAULT_THRESHOLD["lbph"]

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        h, w = bgr.shape[:2]
        scale = 1.0
        small = bgr
        if max(h, w) > 1000:            # 大图先缩小，Haar 在 4K 图上会慢到几秒
            scale = 1000.0 / max(h, w)
            small = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        min_px = max(24, int(self.min_face * scale))
        rects = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(min_px, min_px))
        if len(rects) == 0:
            return []
        boxes = merge_boxes([[int(v / scale) for v in r] for r in rects])
        # Haar 在纹理复杂的背景上会误检：用肤色比例再筛一次（BGR 转 YCrCb）
        kept = [b for b in boxes if skin_ratio(bgr, b) >= 0.45]
        if not kept and boxes:          # 黑白照 / 特殊光照：全被滤掉就保留最大的那个
            kept = [boxes[0]]
        dets = [Detection(b) for b in kept]
        dets.sort(key=lambda d: d.area, reverse=True)
        return dets

    def embed(self, bgr: np.ndarray, det: Detection) -> np.ndarray | None:
        face = crop_face(bgr, det.box)
        return lbph_descriptor(face).reshape(-1)

    @staticmethod
    def distance(feat: np.ndarray, gallery: np.ndarray) -> np.ndarray:
        return chi2_distance(feat.reshape(GRID * GRID, LBP_BINS), gallery)


def crop_face(bgr: np.ndarray, box, margin: float = 0.18) -> np.ndarray:
    """按检测框裁人脸：外扩一点、补成正方形、防止越界。"""
    x, y, w, h = (int(v) for v in box)
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h) * (1.0 + 2 * margin)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(round(side)), y0 + int(round(side))
    H, W = bgr.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return cv2.resize(bgr, (FACE_SIZE, FACE_SIZE))
    return bgr[y0:y1, x0:x1]


def make_backend(name: str = "auto", min_face: int = MIN_FACE_PX):
    """auto：有 SFace 模型就用 SFace，否则退回 LBPH。"""
    if name == "sface":
        return SfaceBackend(min_face)
    if name == "lbph":
        return LbphBackend(min_face)
    if YUNET_ONNX.exists() and SFACE_ONNX.exists():
        try:
            return SfaceBackend(min_face)
        except Exception as exc:  # 模型坏了就退回传统算法
            print(f"[提示] SFace 初始化失败（{exc}），改用 LBPH")
    return LbphBackend(min_face)


def l2norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 0 else v.astype(np.float32)


# ---------------------------------------------------------------------------
# 特征库：所谓"训练"就是这一步，把照片算成特征矩阵存盘（通常 < 1 秒）
# ---------------------------------------------------------------------------
def gallery_paths(backend_name: str) -> tuple[Path, Path]:
    return MODEL_DIR / f"gallery_{backend_name}.npz", MODEL_DIR / f"gallery_{backend_name}.json"


def load_gallery(backend_name: str):
    npz, js = gallery_paths(backend_name)
    if not (npz.exists() and js.exists()):
        return None, [], []
    try:
        feats = np.load(npz)["feats"].astype(np.float32)
        meta = json.loads(js.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return None, [], []
    entries = meta.get("entries", [])
    return feats, [e["name"] for e in entries], entries


def save_gallery(backend_name: str, feats: np.ndarray, entries: list[dict]) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    npz, js = gallery_paths(backend_name)
    np.savez_compressed(npz, feats=feats.astype(np.float32))
    payload = {
        "backend": backend_name,
        "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_features": int(len(feats)),
        "entries": entries,
    }
    js.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def gallery_summary(names: list[str]) -> str:
    if not names:
        return "（空）"
    counts: dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    return "、".join(f"{k}({v}张)" for k, v in sorted(counts.items()))


def build_gallery(backend, verbose: bool = True) -> int:
    """扫描 faces/<人名>/ 下所有照片，重建特征库。返回特征条数。"""
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    all_feats: list[np.ndarray] = []
    entries: list[dict] = []

    persons = sorted(p for p in FACES_DIR.iterdir() if p.is_dir())
    if not persons:
        if verbose:
            print("faces/ 里还没有任何人的照片。先执行：")
            print("  python face_app.py enroll --name 姓名 --src 照片目录")
        for p in gallery_paths(backend.name):
            p.unlink(missing_ok=True)
        return 0

    for person_dir in persons:
        name = person_dir.name
        n_ok = n_skip = 0
        for img_path in list_images(person_dir):
            img = imread(img_path)
            if img is None:
                n_skip += 1
                continue
            dets = backend.detect(img)
            if not dets:
                n_skip += 1
                if verbose:
                    print(f"  [跳过] {img_path.name}：没检测到人脸")
                continue
            feat = backend.embed(img, dets[0])   # 多张脸时取最大的那张
            if feat is None:
                n_skip += 1
                continue
            all_feats.append(feat)
            entries.append({"name": name, "source": str(img_path.relative_to(ROOT)), "backend": backend.name})
            n_ok += 1
        if verbose:
            print(f"  {name:<12s} 可用照片 {n_ok} 张" + (f"（跳过 {n_skip} 张）" if n_skip else ""))

    if not all_feats:
        print("没有可用的人脸特征，特征库未生成。")
        for p in gallery_paths(backend.name):
            p.unlink(missing_ok=True)
        return 0

    save_gallery(backend.name, np.stack(all_feats), entries)
    return len(all_feats)


def rebuild_all(min_face: int = MIN_FACE_PX, verbose_backend: str | None = None) -> dict[str, int]:
    """把可用的后端都重建一遍（录入/删除后调用，避免两个库不同步）。"""
    counts: dict[str, int] = {}
    for bname in ("sface", "lbph"):
        if bname == "sface" and not (YUNET_ONNX.exists() and SFACE_ONNX.exists()):
            continue
        try:
            backend = make_backend(bname, min_face)
        except Exception:
            continue
        counts[bname] = build_gallery(backend, verbose=(bname == verbose_backend))
    return counts


# ---------------------------------------------------------------------------
# 识别
# ---------------------------------------------------------------------------
def recognize_image(backend, img: np.ndarray, feats, names, threshold: float) -> list[dict]:
    results: list[dict] = []
    for det in backend.detect(img):
        x, y, w, h = det.box
        r = {"box": [x, y, w, h], "name": "未知", "distance": None,
             "score": 0.0, "threshold": threshold}
        if feats is not None and len(feats):
            feat = backend.embed(img, det)
            if feat is not None:
                d = np.asarray(backend.distance(feat, feats), dtype=np.float64)
                per_person: dict[str, float] = {}
                for idx in np.argsort(d):          # 同一个人取最近的那张照片
                    per_person.setdefault(names[int(idx)], float(d[int(idx)]))
                pname, pdist = min(per_person.items(), key=lambda kv: kv[1])
                pdist = max(0.0, pdist)            # 避免出现 -0.0
                r["distance"] = round(pdist, 4)
                if pdist <= threshold:
                    r["name"] = pname
                    r["score"] = round(float(max(0.0, 1.0 - pdist / threshold)), 4)
                else:
                    r["closest"] = pname           # 太不像任何人：仍记录最接近者，方便调试
                    r["closest_distance"] = round(pdist, 4)
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# 可视化（中文标签用 Pillow 画，OpenCV 的 putText 显示不了中文）
# ---------------------------------------------------------------------------
_FONT_CACHE: dict[int, object] = {}


def _pil_font(size: int):
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for p in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhl.ttc",
              r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc"):
        if Path(p).exists():
            try:
                font = ImageFont.truetype(p, size)
                _FONT_CACHE[size] = font
                return font
            except OSError:
                continue
    return None


def draw_results(img: np.ndarray, results: list[dict]) -> np.ndarray:
    out = img.copy()
    H = out.shape[0]
    thick = max(2, int(round(H / 400)))
    font_size = max(14, int(round(H / 32)))
    labels = []
    for r in results:
        x, y, w, h = r["box"]
        known = r["name"] != "未知"
        color = (0, 190, 0) if known else (0, 0, 230)      # BGR
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thick)
        text = r["name"] if known else "未知"
        if r.get("distance") is not None:
            text += f"  {r['distance']:.2f}"
        labels.append((x, y, text, color))

    font = _pil_font(font_size)
    if font is None:
        for x, y, text, color in labels:
            cv2.putText(out, text.encode("ascii", "replace").decode(), (x, max(14, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_size / 32.0, color, thick, cv2.LINE_AA)
        return out

    from PIL import Image as PILImage, ImageDraw
    pil = PILImage.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    for x, y, text, color in labels:
        rgb = (color[2], color[1], color[0])
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ty = max(0, y - th - 10)
        draw.rectangle([x, ty, x + tw + 12, ty + th + 10], fill=rgb)
        draw.text((x + 6, ty + 3), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 子命令
# ---------------------------------------------------------------------------
def cmd_download(args: argparse.Namespace) -> int:
    """下载 SFace 需要的两个 onnx 模型（GitHub 直连不通时自动走镜像）。"""
    import urllib.request

    DNN_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx", 232589),
        ("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx", 38696353),
    ]
    prefixes = [
        "https://hf-mirror.com/",                                      # 国内可达
        "https://huggingface.co/",
        "https://ghproxy.net/https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/",
    ]
    for repo, fname, min_size in jobs:
        dst = DNN_DIR / fname
        if dst.exists() and dst.stat().st_size >= min_size:
            print(f"[跳过] {fname} 已存在（{dst.stat().st_size / 1e6:.1f} MB）")
            continue
        if repo.startswith("opencv/"):
            urls = [f"{p}{repo}/resolve/main/{fname}" for p in prefixes[:2]]
            sub = "face_detection_yunet" if "detection" in fname else "face_recognition_sface"
            urls.append(f"{prefixes[2]}{sub}/{fname}")
        for url in urls:
            try:
                print(f"[下载] {url}")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = resp.read()
                if len(data) < min_size or data[:4] == b"vers":   # 太小 / 是 Git-LFS 指针
                    print(f"       内容不对（{len(data)} 字节），换下一个源")
                    continue
                dst.write_bytes(data)
                print(f"       完成：{dst}（{len(data) / 1e6:.1f} MB）")
                break
            except Exception as exc:
                print(f"       失败：{type(exc).__name__}: {str(exc)[:80]}")
        else:
            print(f"[错误] {fname} 下载失败，可以手动下载后放进 {DNN_DIR}")
            print("       （也可以继续用 lbph 后端：python face_app.py train --backend lbph）")
            return 1
    print("\n模型就绪。现在可以用 sface 后端了：")
    print("  python face_app.py train --backend sface")
    return 0


def cmd_enroll(args: argparse.Namespace) -> int:
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    name = args.name.strip()
    if not name or name in {".", ".."}:
        print("人名不能为空")
        return 2
    src = Path(args.src).expanduser()
    files = list_images(src)
    if not files:
        print(f"在 {src} 里没找到图片（支持 {', '.join(sorted(IMG_EXTS))}）")
        return 2

    backend = make_backend(args.backend, args.min_face)
    dst = FACES_DIR / name
    if dst.exists():
        if args.force:
            shutil.rmtree(dst)
        else:
            print(f"[提示] {dst} 已存在，新照片会追加；要重新开始请加 --force")
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    for i, f in enumerate(files):
        target = dst / f"{i:03d}_{f.name}"
        shutil.copyfile(f, target)
        img = imread(target)
        if img is None:
            print(f"  [坏图] {f.name}")
            continue
        if not backend.detect(img):
            print(f"  [没人脸] {f.name}")
        copied += 1
    print(f"已把 {copied} 张照片放进 {dst}")

    print(f'正在生成特征库（这就是本程序的"训练"，通常 1 秒内）…')
    t0 = time.perf_counter()
    counts = rebuild_all(args.min_face, verbose_backend=backend.name)
    cost = time.perf_counter() - t0
    detail = " / ".join(f"{k} {v} 条" for k, v in counts.items())
    print(f"完成：{detail}，用时 {cost:.2f}s")
    return 0 if any(counts.values()) else 1


def cmd_train(args: argparse.Namespace) -> int:
    backend = make_backend(args.backend, args.min_face)
    print(f"后端：{backend.label}")
    print("扫描 faces/ 并重建特征库…")
    t0 = time.perf_counter()
    n = build_gallery(backend)
    cost = time.perf_counter() - t0
    npz, _ = gallery_paths(backend.name)
    print(f"完成：{n} 条人脸特征，用时 {cost:.2f}s -> {npz}")
    if n == 0:
        return 1
    print(f"当前库：{gallery_summary(load_gallery(backend.name)[1])}")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    rows = []
    for bname in ("sface", "lbph"):
        feats, names, _meta = load_gallery(bname)
        npz, _ = gallery_paths(bname)
        if feats is None:
            rows.append(f"  {bname:<6s} 未生成")
        else:
            rows.append(f"  {bname:<6s} {len(feats)} 条特征 / {len(set(names))} 个身份：{gallery_summary(names)}")
    print("特征库状态：")
    print("\n".join(rows))
    if not FACES_DIR.exists() or not any(p.is_dir() for p in FACES_DIR.iterdir()):
        print("\nfaces/ 还是空的，先 enroll 某人的照片。")
    return 0


def cmd_remove(args: argparse.Namespace) -> int:
    d = FACES_DIR / args.name
    if not d.exists():
        print(f"没有这个人：{args.name}")
        return 1
    shutil.rmtree(d)
    print(f"已删除 {d} 下的照片")
    counts = rebuild_all(args.min_face)
    print("特征库已重建：" + (" / ".join(f"{k} {v} 条" for k, v in counts.items()) if counts else "（空）"))
    return 0


def cmd_recognize(args: argparse.Namespace) -> int:
    backend = make_backend(args.backend, args.min_face)
    feats, names, _ = load_gallery(backend.name)
    threshold = args.threshold if args.threshold is not None else backend.threshold

    inputs: list[Path] = []
    if args.image:
        inputs.append(Path(args.image))
    if args.dir:
        inputs += list_images(Path(args.dir))
    if not inputs:
        print("请用 --image 指定图片，或用 --dir 指定文件夹")
        return 2

    if feats is None:
        print(f"警告：后端 {backend.name} 还没有特征库，本次只画框不认人。")
        print("     先录入：python face_app.py enroll --name 姓名 --src 照片目录")

    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"后端：{backend.label}    判定阈值：{threshold}")
    report = []
    for path in inputs:
        img = imread(path)
        if img is None:
            print(f"[跳过] 打不开：{path}")
            continue
        t0 = time.perf_counter()
        results = recognize_image(backend, img, feats, names, threshold)
        ms = (time.perf_counter() - t0) * 1000

        print(f"\n{path.name}  ({img.shape[1]}x{img.shape[0]}，{len(results)} 张脸，{ms:.0f} ms)")
        if not results:
            print("  没有检测到人脸")
        for i, r in enumerate(results):
            x, y, w, h = r["box"]
            if r["name"] == "未知":
                extra = ""
                if "closest" in r:
                    extra = f"  最接近：{r['closest']}（距离 {r['closest_distance']}）"
                print(f"  #{i + 1} 未知            框=({x},{y},{w},{h}){extra}")
            else:
                print(f"  #{i + 1} {r['name']:<12s} 距离 {r['distance']:.3f}  可信度 {r['score']:.2f}  框=({x},{y},{w},{h})")

        item = {"file": str(path), "faces": results}
        if out_dir:
            dst = out_dir / f"{path.stem}_result{path.suffix or '.jpg'}"
            imwrite(dst, draw_results(img, results))
            item["output"] = str(dst)
            print(f"  已保存：{dst}")
        report.append(item)

    if args.json:
        js = Path(args.json) if isinstance(args.json, str) else (out_dir or OUT_DIR) / "report.json"
        js.parent.mkdir(parents=True, exist_ok=True)
        js.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 报告：{js}")
    return 0


def cmd_camera(args: argparse.Namespace) -> int:
    backend = make_backend(args.backend, args.min_face)
    feats, names, _ = load_gallery(backend.name)
    threshold = args.threshold if args.threshold is not None else backend.threshold
    if feats is None:
        print(f"提示：后端 {backend.name} 还没有特征库，画面里只会画框。")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"打不开摄像头（编号 {args.camera}）。换个编号试试，或检查系统隐私设置。")
        return 1
    print("摄像头已打开，按 Esc / q 退出。")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            results = recognize_image(backend, frame, feats, names, threshold)
            cv2.imshow("face_app  (Esc to quit)", draw_results(frame, results))
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """环境自检：不需要事先录入，把整条链路跑一遍。"""
    print(f"Python {sys.version.split()[0]}  |  OpenCV {cv2.__version__}  |  NumPy {np.__version__}")
    ok = True
    backend = make_backend(args.backend, args.min_face)
    print(f"[1/4] 后端就绪：{backend.label}")

    rng = np.random.default_rng(0)
    dim = 128 if backend.name == "sface" else GRID * GRID * LBP_BINS
    a = l2norm(rng.random(dim).astype(np.float32))
    b = l2norm((a + 0.05 * rng.random(dim)).astype(np.float32))
    c = l2norm(rng.random(dim).astype(np.float32))
    d_same = float(backend.distance(a, b[None])[0])
    d_diff = float(backend.distance(a, c[None])[0])
    print(f"[2/4] 距离函数：同源={d_same:.4f}  不同={d_diff:.4f}（应 同源 < 不同）")
    ok &= d_same < d_diff

    if args.image:
        img = imread(args.image)
        if img is None:
            print(f"[3/4] 打不开图片：{args.image}")
            return 1
        dets = backend.detect(img)
        print(f"[3/4] {Path(args.image).name}：检测到 {len(dets)} 张脸")
        if dets:
            feat = backend.embed(img, dets[0])
            print(f"      最大人脸特征维度 {0 if feat is None else feat.shape[0]}")
            if args.out:
                imwrite(args.out, draw_results(img, [{"box": list(dets[0].box), "name": "未知", "distance": None}]))
                print(f"      标注图已保存：{args.out}")
        else:
            ok = False
    else:
        print("[3/4] 没给 --image，跳过真实图片测试（加 --image 你的照片.jpg 可验证）")

    feats, names, _ = load_gallery(backend.name)
    print("[4/4] 特征库：" + ("未生成" if feats is None else f"{len(feats)} 条 / {gallery_summary(names)}"))
    print("\n结论：" + ("全链路正常 ✅" if ok else "有环节异常 ❌，把上面的报错贴出来即可"))
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="face_app.py",
        description="不用训练深度模型的人脸识别（OpenCV 预训练模型 / LBPH 传统算法）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""示例：
  python face_app.py download
  python face_app.py enroll --name 张三 --src photos/zhangsan
  python face_app.py recognize --image group.jpg --out output
  python face_app.py camera
""",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_backend(sp, with_threshold=False):
        sp.add_argument("--backend", choices=["auto", "sface", "lbph"], default="auto",
                        help="auto=有模型就用 sface，否则 lbph（默认）")
        sp.add_argument("--min-face", type=int, default=MIN_FACE_PX, help="最小人脸像素（默认 60）")
        if with_threshold:
            sp.add_argument("--threshold", type=float, default=None,
                            help="判定阈值（距离越小越严格，默认按后端：sface 0.637 / lbph 0.20）")

    sp = sub.add_parser("download", help="下载 SFace 预训练模型（约 39MB）")
    sp.set_defaults(func=cmd_download)

    sp = sub.add_parser("enroll", help="录入某人的照片并重建特征库")
    sp.add_argument("--name", required=True, help="人名（可用中文）")
    sp.add_argument("--src", required=True, help="照片文件或文件夹")
    sp.add_argument("--force", action="store_true", help="先清空这个人已有的照片")
    add_backend(sp)
    sp.set_defaults(func=cmd_enroll)

    sp = sub.add_parser("train", help="扫描 faces/ 重建特征库（秒级）")
    add_backend(sp)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("list", help="查看特征库状态")
    sp.set_defaults(func=cmd_list)

    sp = sub.add_parser("remove", help="删除某个人并重建特征库")
    sp.add_argument("--name", required=True)
    add_backend(sp)
    sp.set_defaults(func=cmd_remove)

    sp = sub.add_parser("recognize", help="识别图片 / 文件夹里的人脸")
    sp.add_argument("--image", help="单张图片")
    sp.add_argument("--dir", help="图片文件夹")
    sp.add_argument("--out", help="标注结果保存目录")
    sp.add_argument("--json", nargs="?", const=True, help="输出 JSON 报告（可带路径）")
    add_backend(sp, with_threshold=True)
    sp.set_defaults(func=cmd_recognize)

    sp = sub.add_parser("camera", help="摄像头实时识别")
    sp.add_argument("--camera", type=int, default=0, help="摄像头编号（默认 0）")
    add_backend(sp, with_threshold=True)
    sp.set_defaults(func=cmd_camera)

    sp = sub.add_parser("check", help="环境自检")
    sp.add_argument("--image", help="拿一张照片做真实验证")
    sp.add_argument("--out", help="标注图保存路径")
    add_backend(sp)
    sp.set_defaults(func=cmd_check)

    return p


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if sys.version_info < (3, 9):
        print("需要 Python 3.9 及以上")
        return 2

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except FileNotFoundError as exc:
        print(exc)
        return 3
    except KeyboardInterrupt:
        print("\n已取消")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
