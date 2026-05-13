# app.py
# -*- coding: utf-8 -*-

import os
import math
import tempfile
from typing import Dict, List, Tuple

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import matplotlib
import matplotlib.pyplot as plt


# =========================
# 中文字体与页面基础配置
# =========================

def setup_chinese_font():
    """
    自动寻找 Linux / Windows / macOS 常见中文字体，避免 Matplotlib 图像中文显示成口口口。
    Streamlit 页面文字通常不会乱码，主要问题来自 Matplotlib / PIL 绘图。
    """
    font_candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ]

    selected_font = None
    for path in font_candidates:
        if os.path.exists(path):
            selected_font = path
            break

    if selected_font:
        matplotlib.font_manager.fontManager.addfont(selected_font)
        font_name = matplotlib.font_manager.FontProperties(fname=selected_font).get_name()
        matplotlib.rcParams["font.family"] = font_name
        matplotlib.rcParams["axes.unicode_minus"] = False

    return selected_font


CHINESE_FONT_PATH = setup_chinese_font()


st.set_page_config(
    page_title="图像颜色空间与图像插值实验平台",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================
# 自定义页面样式
# =========================

st.markdown(
    """
    <style>
    .main {
        background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 100%);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }

    .hero-card {
        padding: 2rem 2.2rem;
        border-radius: 28px;
        background: linear-gradient(135deg, #111827 0%, #1e293b 48%, #312e81 100%);
        color: white;
        box-shadow: 0 18px 45px rgba(15, 23, 42, 0.22);
        margin-bottom: 1.4rem;
    }

    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.45rem;
        letter-spacing: -0.03em;
    }

    .hero-subtitle {
        font-size: 1.02rem;
        line-height: 1.8;
        color: #e5e7eb;
        max-width: 880px;
    }

    .metric-card {
        padding: 1rem 1.2rem;
        border-radius: 20px;
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.25);
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.08);
    }

    .section-card {
        padding: 1.35rem;
        border-radius: 24px;
        background: rgba(255, 255, 255, 0.94);
        border: 1px solid rgba(148, 163, 184, 0.22);
        box-shadow: 0 12px 36px rgba(15, 23, 42, 0.08);
        margin-bottom: 1rem;
    }

    .small-muted {
        color: #64748b;
        font-size: 0.92rem;
        line-height: 1.65;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 999px;
        padding: 0.65rem 1.15rem;
        background-color: #ffffff;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }

    .stTabs [aria-selected="true"] {
        background: #111827 !important;
        color: white !important;
    }

    div[data-testid="stSidebar"] {
        background: #f8fafc;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.3rem;
    }

    .footer-note {
        margin-top: 2rem;
        padding: 1rem 1.2rem;
        border-radius: 18px;
        background: rgba(15, 23, 42, 0.05);
        color: #475569;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================
# 工具函数
# =========================

def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def rgb_to_bgr(img_rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def normalize_to_uint8(channel: np.ndarray) -> np.ndarray:
    """
    将单通道数据拉伸到 0-255，便于可视化。
    """
    channel = channel.astype(np.float32)
    min_val = float(np.min(channel))
    max_val = float(np.max(channel))
    if max_val - min_val < 1e-8:
        return np.zeros_like(channel, dtype=np.uint8)
    out = (channel - min_val) / (max_val - min_val) * 255.0
    return out.astype(np.uint8)


def create_sample_image(width: int = 720, height: int = 480) -> np.ndarray:
    """
    生成一张内置样例图：包含渐变、几何图形、边缘和颜色块。
    用于无上传图片时的实验。
    """
    x = np.linspace(0, 1, width)
    y = np.linspace(0, 1, height)
    xx, yy = np.meshgrid(x, y)

    r = (255 * xx).astype(np.uint8)
    g = (255 * yy).astype(np.uint8)
    b = (255 * (1 - xx * yy)).astype(np.uint8)

    img = np.stack([r, g, b], axis=2)

    cv2.rectangle(img, (50, 60), (230, 210), (255, 80, 80), -1)
    cv2.circle(img, (430, 150), 85, (80, 220, 120), -1)
    cv2.ellipse(img, (555, 335), (105, 58), 18, 0, 360, (90, 140, 255), -1)
    cv2.line(img, (45, 390), (680, 275), (255, 255, 255), 8)
    cv2.line(img, (45, 410), (680, 295), (20, 20, 20), 3)

    for i in range(8):
        color = (
            int(80 + i * 20),
            int(220 - i * 16),
            int(80 + i * 15)
        )
        cv2.rectangle(img, (280 + i * 38, 300), (310 + i * 38, 390), color, -1)

    return img


def resize_for_display(img_rgb: np.ndarray, max_side: int = 1100) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale >= 1.0:
        return img_rgb
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def get_color_spaces(img_rgb: np.ndarray) -> Dict[str, Tuple[np.ndarray, List[str]]]:
    """
    返回不同颜色空间图像和通道名称。
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    return {
        "RGB": (img_rgb, ["R 红色通道", "G 绿色通道", "B 蓝色通道"]),
        "HSV": (hsv, ["H 色相通道", "S 饱和度通道", "V 明度通道"]),
        "LAB": (lab, ["L 亮度通道", "A 绿-红通道", "B 蓝-黄通道"]),
        "YCrCb": (ycrcb, ["Y 亮度通道", "Cr 红色色差信号", "Cb 蓝色色差信号"]),
        "灰度": (gray, ["Gray 灰度通道"]),
    }


def split_channels_for_display(space_img: np.ndarray, channel_names: List[str]) -> List[Tuple[str, np.ndarray]]:
    """
    将颜色空间图像拆成单通道可视化图像。
    """
    if space_img.ndim == 2:
        return [(channel_names[0], space_img)]

    outputs = []
    for i, name in enumerate(channel_names):
        ch = space_img[:, :, i]
        outputs.append((name, normalize_to_uint8(ch)))
    return outputs


def make_histogram_figure(img_rgb: np.ndarray):
    """
    绘制 RGB 三通道直方图。
    """
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)

    channel_info = [
        ("R 通道", img_rgb[:, :, 0]),
        ("G 通道", img_rgb[:, :, 1]),
        ("B 通道", img_rgb[:, :, 2]),
    ]

    for label, channel in channel_info:
        ax.hist(channel.ravel(), bins=64, alpha=0.45, label=label)

    ax.set_title("RGB 通道像素分布直方图")
    ax.set_xlabel("像素值")
    ax.set_ylabel("频数")
    ax.legend()
    ax.grid(alpha=0.22)
    fig.tight_layout()
    return fig


def interpolation_flag(method: str) -> int:
    if method == "最近邻插值":
        return cv2.INTER_NEAREST
    if method == "双线性插值":
        return cv2.INTER_LINEAR
    return cv2.INTER_LINEAR


def scale_image(img_rgb: np.ndarray, scale_x: float, scale_y: float, method: str) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    new_w = max(1, int(round(w * scale_x)))
    new_h = max(1, int(round(h * scale_y)))
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=interpolation_flag(method))


def resize_image(img_rgb: np.ndarray, new_w: int, new_h: int, method: str) -> np.ndarray:
    return cv2.resize(img_rgb, (new_w, new_h), interpolation=interpolation_flag(method))


def rotate_image(img_rgb: np.ndarray, angle: float, scale: float, method: str, keep_canvas: bool = True) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    center = (w / 2, h / 2)

    matrix = cv2.getRotationMatrix2D(center, angle, scale)

    if keep_canvas:
        cos_val = abs(matrix[0, 0])
        sin_val = abs(matrix[0, 1])
        new_w = int((h * sin_val) + (w * cos_val))
        new_h = int((h * cos_val) + (w * sin_val))

        matrix[0, 2] += (new_w / 2) - center[0]
        matrix[1, 2] += (new_h / 2) - center[1]
    else:
        new_w, new_h = w, h

    result = cv2.warpAffine(
        img_rgb,
        matrix,
        (new_w, new_h),
        flags=interpolation_flag(method),
        borderMode=cv2.BORDER_REFLECT_101
    )
    return result


def stretch_shear_image(
    img_rgb: np.ndarray,
    stretch_x: float,
    stretch_y: float,
    shear_x: float,
    shear_y: float,
    method: str
) -> np.ndarray:
    """
    拉伸 + 错切变换。
    shear_x 表示 x 方向错切，shear_y 表示 y 方向错切。
    """
    h, w = img_rgb.shape[:2]

    matrix = np.array([
        [stretch_x, shear_x, 0],
        [shear_y, stretch_y, 0]
    ], dtype=np.float32)

    corners = np.array([
        [0, 0],
        [w, 0],
        [0, h],
        [w, h]
    ], dtype=np.float32)

    transformed = cv2.transform(np.array([corners]), matrix)[0]
    min_x, min_y = np.min(transformed, axis=0)
    max_x, max_y = np.max(transformed, axis=0)

    new_w = max(1, int(math.ceil(max_x - min_x)))
    new_h = max(1, int(math.ceil(max_y - min_y)))

    matrix[0, 2] -= min_x
    matrix[1, 2] -= min_y

    result = cv2.warpAffine(
        img_rgb,
        matrix,
        (new_w, new_h),
        flags=interpolation_flag(method),
        borderMode=cv2.BORDER_REFLECT_101
    )
    return result


def compare_nearest_bilinear(img_rgb: np.ndarray, operation: str, params: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    同一操作下对比最近邻与双线性插值。
    """
    if operation == "按比例缩放":
        nearest = scale_image(img_rgb, params["scale_x"], params["scale_y"], "最近邻插值")
        linear = scale_image(img_rgb, params["scale_x"], params["scale_y"], "双线性插值")
    elif operation == "指定尺寸":
        nearest = resize_image(img_rgb, params["new_w"], params["new_h"], "最近邻插值")
        linear = resize_image(img_rgb, params["new_w"], params["new_h"], "双线性插值")
    elif operation == "旋转":
        nearest = rotate_image(img_rgb, params["angle"], params["rotate_scale"], "最近邻插值", params["keep_canvas"])
        linear = rotate_image(img_rgb, params["angle"], params["rotate_scale"], "双线性插值", params["keep_canvas"])
    else:
        nearest = stretch_shear_image(
            img_rgb,
            params["stretch_x"],
            params["stretch_y"],
            params["shear_x"],
            params["shear_y"],
            "最近邻插值"
        )
        linear = stretch_shear_image(
            img_rgb,
            params["stretch_x"],
            params["stretch_y"],
            params["shear_x"],
            params["shear_y"],
            "双线性插值"
        )

    return nearest, linear


def image_info(img_rgb: np.ndarray) -> Dict[str, str]:
    h, w = img_rgb.shape[:2]
    return {
        "图像尺寸": f"{w} × {h}",
        "通道数": str(img_rgb.shape[2] if img_rgb.ndim == 3 else 1),
        "数据类型": str(img_rgb.dtype),
        "像素范围": f"{int(np.min(img_rgb))} - {int(np.max(img_rgb))}",
    }


def to_downloadable_png(img_rgb: np.ndarray) -> bytes:
    pil_img = Image.fromarray(img_rgb.astype(np.uint8))
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        pil_img.save(tmp.name, format="PNG")
        tmp.seek(0)
        data = open(tmp.name, "rb").read()
    try:
        os.remove(tmp.name)
    except Exception:
        pass
    return data


def create_channel_preview_grid(channel_items: List[Tuple[str, np.ndarray]], cols_per_row: int = 3):
    """
    在页面中网格展示通道。
    """
    for i in range(0, len(channel_items), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, channel_items[i:i + cols_per_row]):
            name, img = item
            with col:
                st.markdown(f"**{name}**")
                st.image(img, use_container_width=True, clamp=True)


# =========================
# 顶部介绍
# =========================

st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">图像颜色空间与图像插值实验平台</div>
        <div class="hero-subtitle">
            支持 RGB、HSV、LAB、YCrCb 与灰度空间的通道拆分展示；
            支持最近邻插值、双线性插值下的缩放、指定尺寸、旋转、拉伸与错切变换。
            页面可交互调参，适合作为课程展示与实验演示。
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# =========================
# 侧边栏：输入图像
# =========================

with st.sidebar:
    st.markdown("## 图像输入")

    source_type = st.radio(
        "选择图像来源",
        ["使用内置示例图", "上传本地图像"],
        index=0
    )

    uploaded_file = None
    if source_type == "上传本地图像":
        uploaded_file = st.file_uploader(
            "上传 PNG / JPG / JPEG 图像",
            type=["png", "jpg", "jpeg", "bmp", "webp"]
        )

    if source_type == "上传本地图像" and uploaded_file is not None:
        pil_image = Image.open(uploaded_file)
        img_rgb = pil_to_rgb_array(pil_image)
    else:
        img_rgb = create_sample_image()

    max_display_side = st.slider(
        "页面预览最大边长",
        min_value=480,
        max_value=1600,
        value=1100,
        step=80
    )

    display_img = resize_for_display(img_rgb, max_display_side)

    st.markdown("---")
    st.markdown("## 当前图像信息")
    info = image_info(img_rgb)
    for key, value in info.items():
        st.markdown(f"**{key}：** {value}")


# =========================
# 主体：原图和基本信息
# =========================

top_left, top_right = st.columns([1.15, 0.85], gap="large")

with top_left:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 原始图像")
    st.image(display_img, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with top_right:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 实验内容")
    st.markdown(
        """
        <div class="small-muted">
        本实验将图像处理中的两个基础模块整合到一个交互式页面中：
        <br><br>
        <b>颜色空间：</b>观察同一图像在 RGB、HSV、LAB、YCrCb、灰度空间下的通道差异。
        <br>
        <b>图像插值：</b>比较最近邻插值与双线性插值在缩放、旋转、拉伸等操作下的视觉效果差异。
        </div>
        """,
        unsafe_allow_html=True
    )

    metric_cols = st.columns(2)
    with metric_cols[0]:
        st.metric("宽度", f"{img_rgb.shape[1]} px")
    with metric_cols[1]:
        st.metric("高度", f"{img_rgb.shape[0]} px")

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# Tabs
# =========================

tab_color, tab_interp, tab_compare, tab_summary = st.tabs(
    ["颜色空间通道", "图像插值操作", "插值效果对比", "实验说明"]
)


# =========================
# 颜色空间 Tab
# =========================

with tab_color:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 颜色空间转换与通道拆分")

    color_spaces = get_color_spaces(img_rgb)

    selected_space = st.selectbox(
        "选择颜色空间",
        list(color_spaces.keys()),
        index=0
    )

    space_img, channel_names = color_spaces[selected_space]

    col_a, col_b = st.columns([1, 1], gap="large")

    with col_a:
        st.markdown(f"#### {selected_space} 空间整体显示")

        if selected_space == "RGB":
            st.image(space_img, use_container_width=True)
        elif selected_space == "灰度":
            st.image(space_img, use_container_width=True, clamp=True)
        else:
            st.markdown(
                '<div class="small-muted">非 RGB 颜色空间中的数值不一定适合直接作为彩色图像显示，因此这里展示其数值归一化后的可视化结果。</div>',
                unsafe_allow_html=True
            )
            pseudo_rgb = np.zeros_like(img_rgb)
            if space_img.ndim == 3:
                for i in range(3):
                    pseudo_rgb[:, :, i] = normalize_to_uint8(space_img[:, :, i])
                st.image(pseudo_rgb, use_container_width=True, clamp=True)

    with col_b:
        st.markdown("#### RGB 像素分布")
        fig = make_histogram_figure(img_rgb)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.markdown("#### 通道图像")
    channel_items = split_channels_for_display(space_img, channel_names)
    create_channel_preview_grid(channel_items, cols_per_row=3)

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# 图像插值 Tab
# =========================

with tab_interp:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 图像插值与几何变换")

    control_col, result_col = st.columns([0.9, 1.35], gap="large")

    with control_col:
        operation = st.selectbox(
            "选择图像操作",
            ["按比例缩放", "指定尺寸", "旋转", "拉伸与错切"],
            index=0
        )

        method = st.radio(
            "选择插值算法",
            ["最近邻插值", "双线性插值"],
            horizontal=True
        )

        params = {}

        if operation == "按比例缩放":
            params["scale_x"] = st.slider("横向缩放倍数", 0.1, 4.0, 1.6, 0.1)
            params["scale_y"] = st.slider("纵向缩放倍数", 0.1, 4.0, 1.6, 0.1)

            result_img = scale_image(
                img_rgb,
                params["scale_x"],
                params["scale_y"],
                method
            )

        elif operation == "指定尺寸":
            default_w = img_rgb.shape[1]
            default_h = img_rgb.shape[0]

            params["new_w"] = st.number_input(
                "目标宽度 px",
                min_value=16,
                max_value=4096,
                value=int(default_w),
                step=16
            )
            params["new_h"] = st.number_input(
                "目标高度 px",
                min_value=16,
                max_value=4096,
                value=int(default_h),
                step=16
            )

            result_img = resize_image(
                img_rgb,
                int(params["new_w"]),
                int(params["new_h"]),
                method
            )

        elif operation == "旋转":
            params["angle"] = st.slider("旋转角度", -180.0, 180.0, 30.0, 1.0)
            params["rotate_scale"] = st.slider("旋转缩放系数", 0.2, 2.5, 1.0, 0.05)
            params["keep_canvas"] = st.checkbox("自动扩展画布，避免裁剪", value=True)

            result_img = rotate_image(
                img_rgb,
                params["angle"],
                params["rotate_scale"],
                method,
                params["keep_canvas"]
            )

        else:
            params["stretch_x"] = st.slider("横向拉伸系数", 0.2, 3.0, 1.25, 0.05)
            params["stretch_y"] = st.slider("纵向拉伸系数", 0.2, 3.0, 1.0, 0.05)
            params["shear_x"] = st.slider("横向错切系数", -1.2, 1.2, 0.25, 0.05)
            params["shear_y"] = st.slider("纵向错切系数", -1.2, 1.2, 0.0, 0.05)

            result_img = stretch_shear_image(
                img_rgb,
                params["stretch_x"],
                params["stretch_y"],
                params["shear_x"],
                params["shear_y"],
                method
            )

        st.markdown("#### 当前输出信息")
        result_info = image_info(result_img)
        for key, value in result_info.items():
            st.markdown(f"**{key}：** {value}")

        st.download_button(
            label="下载当前处理结果",
            data=to_downloadable_png(result_img),
            file_name="interpolation_result.png",
            mime="image/png",
            use_container_width=True
        )

    with result_col:
        st.markdown(f"#### 处理结果：{operation} / {method}")
        st.image(
            resize_for_display(result_img, max_display_side),
            use_container_width=True,
            clamp=True
        )

        st.markdown(
            """
            <div class="small-muted">
            最近邻插值计算速度快，边缘容易出现像素块感；
            双线性插值会根据邻近像素加权计算，图像通常更平滑，但边缘可能略微模糊。
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# 插值对比 Tab
# =========================

with tab_compare:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 最近邻插值与双线性插值对比")

    compare_operation = st.selectbox(
        "选择对比操作",
        ["按比例缩放", "指定尺寸", "旋转", "拉伸与错切"],
        index=0,
        key="compare_operation"
    )

    compare_params = {}

    if compare_operation == "按比例缩放":
        p1, p2 = st.columns(2)
        with p1:
            compare_params["scale_x"] = st.slider("横向缩放倍数", 0.1, 4.0, 2.0, 0.1, key="cmp_sx")
        with p2:
            compare_params["scale_y"] = st.slider("纵向缩放倍数", 0.1, 4.0, 2.0, 0.1, key="cmp_sy")

    elif compare_operation == "指定尺寸":
        p1, p2 = st.columns(2)
        with p1:
            compare_params["new_w"] = st.number_input(
                "目标宽度 px",
                min_value=16,
                max_value=4096,
                value=int(img_rgb.shape[1] * 1.8),
                step=16,
                key="cmp_w"
            )
        with p2:
            compare_params["new_h"] = st.number_input(
                "目标高度 px",
                min_value=16,
                max_value=4096,
                value=int(img_rgb.shape[0] * 1.8),
                step=16,
                key="cmp_h"
            )

    elif compare_operation == "旋转":
        p1, p2, p3 = st.columns(3)
        with p1:
            compare_params["angle"] = st.slider("旋转角度", -180.0, 180.0, 35.0, 1.0, key="cmp_angle")
        with p2:
            compare_params["rotate_scale"] = st.slider("旋转缩放系数", 0.2, 2.5, 1.0, 0.05, key="cmp_rotate_scale")
        with p3:
            compare_params["keep_canvas"] = st.checkbox("自动扩展画布", value=True, key="cmp_canvas")

    else:
        p1, p2 = st.columns(2)
        with p1:
            compare_params["stretch_x"] = st.slider("横向拉伸系数", 0.2, 3.0, 1.4, 0.05, key="cmp_stx")
            compare_params["shear_x"] = st.slider("横向错切系数", -1.2, 1.2, 0.3, 0.05, key="cmp_shx")
        with p2:
            compare_params["stretch_y"] = st.slider("纵向拉伸系数", 0.2, 3.0, 1.0, 0.05, key="cmp_sty")
            compare_params["shear_y"] = st.slider("纵向错切系数", -1.2, 1.2, 0.0, 0.05, key="cmp_shy")

    nearest_img, linear_img = compare_nearest_bilinear(img_rgb, compare_operation, compare_params)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### 最近邻插值")
        st.image(
            resize_for_display(nearest_img, max_display_side),
            use_container_width=True,
            clamp=True
        )
        st.caption("特点：保留硬边界，速度快；放大时容易出现锯齿和块状感。")

    with col2:
        st.markdown("#### 双线性插值")
        st.image(
            resize_for_display(linear_img, max_display_side),
            use_container_width=True,
            clamp=True
        )
        st.caption("特点：结果更平滑；对边缘和细节会产生一定程度的模糊。")

    st.markdown("#### 局部放大观察")

    h, w = img_rgb.shape[:2]
    roi_col1, roi_col2, roi_col3, roi_col4 = st.columns(4)

    with roi_col1:
        x_ratio = st.slider("观察区域 X 位置", 0.0, 1.0, 0.35, 0.01)
    with roi_col2:
        y_ratio = st.slider("观察区域 Y 位置", 0.0, 1.0, 0.35, 0.01)
    with roi_col3:
        roi_size = st.slider("观察区域大小", 32, min(260, max(32, min(w, h))), 96, 8)
    with roi_col4:
        zoom_factor = st.slider("局部放大倍数", 2, 10, 5, 1)

    x = int(x_ratio * max(1, w - roi_size))
    y = int(y_ratio * max(1, h - roi_size))
    roi = img_rgb[y:y + roi_size, x:x + roi_size]

    roi_nearest = cv2.resize(
        roi,
        (roi.shape[1] * zoom_factor, roi.shape[0] * zoom_factor),
        interpolation=cv2.INTER_NEAREST
    )
    roi_linear = cv2.resize(
        roi,
        (roi.shape[1] * zoom_factor, roi.shape[0] * zoom_factor),
        interpolation=cv2.INTER_LINEAR
    )

    z1, z2, z3 = st.columns(3, gap="large")
    with z1:
        st.markdown("**原始局部区域**")
        st.image(roi, use_container_width=True)
    with z2:
        st.markdown("**最近邻放大**")
        st.image(roi_nearest, use_container_width=True)
    with z3:
        st.markdown("**双线性放大**")
        st.image(roi_linear, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# 实验说明 Tab
# =========================

with tab_summary:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### 实验原理简述")

    st.markdown(
        """
        #### 1. 颜色空间

        RGB 颜色空间由红、绿、蓝三个通道组成，适合屏幕显示与图像存储。
        HSV 将颜色拆分为色相、饱和度和明度，更接近人对颜色的感知方式。
        LAB 将亮度与颜色信息分离，常用于颜色校正和图像增强。
        YCrCb 将亮度与色差信息分离，常用于图像压缩和视频处理。

        #### 2. 图像插值

        图像在缩放、旋转、拉伸等几何变换后，新图像中的像素位置往往无法刚好对应原图中的整数坐标。
        因此需要通过插值算法估计新位置的像素值。

        **最近邻插值**直接选取距离目标位置最近的原始像素，速度快，但容易产生锯齿和块状感。

        **双线性插值**使用目标点周围四个邻近像素进行加权平均，图像更平滑，但细节边缘可能会略微模糊。

        #### 3. 交互实验观察重点

        可以通过调节缩放比例、旋转角度、拉伸系数和错切系数，观察不同插值算法在边缘、纹理和颜色过渡区域的差异。
        在局部放大观察中，最近邻插值的像素块感和双线性插值的平滑效果会更加明显。
        """
    )

    st.markdown("</div>", unsafe_allow_html=True)


st.markdown(
    """
    <div class="footer-note">
        本页面基于 Python、OpenCV、NumPy、Matplotlib 与 Streamlit 实现。
        所有图像处理过程均在页面交互中实时完成。
    </div>
    """,
    unsafe_allow_html=True
)