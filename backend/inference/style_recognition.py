# style_recognition.py

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示中文
plt.rcParams['axes.unicode_minus'] = False

# 支持的风格类别
STYLE_LABELS = ["流行 Pop", "摇滚 Rock", "爵士 Jazz", "古典 Classical", "电子 Electronic"]


def extract_style_features(features):
    """
    从音乐特征字典中抽取关键数值作为风格识别的输入向量
    """
    tempo = features.get("tempo", 0)
    rms = features.get("rms", 0)
    brightness = features.get("brightness", 0)
    chroma = np.array(features.get("chroma", [0]*12))

    # 基础统计特征
    tempo_n = min(max((tempo - 60) / 140, 0), 1)
    energy_n = min(max(rms / 0.25, 0), 1)
    bright_n = min(max((brightness - 500) / 4000, 0), 1)
    chroma_std = np.std(chroma)
    chroma_mean = np.mean(chroma)

    return np.array([tempo_n, energy_n, bright_n, chroma_std, chroma_mean])


def analyze_style(features):
    """
    🎧 基于启发式权重的音乐风格识别
    可直接替换为AI模型版本
    """
    X = extract_style_features(features)

    # 各风格的“典型特征权重模板”
    # [tempo, energy, brightness, chroma_std, chroma_mean]
    W = np.array([
        [0.6, 0.6, 0.6, 0.4, 0.5],  # Pop: 中速, 亮度适中
        [0.9, 0.9, 0.8, 0.6, 0.4],  # Rock: 快节奏, 高能量
        [0.4, 0.3, 0.5, 0.8, 0.6],  # Jazz: 慢节奏, 色度变化大
        [0.3, 0.4, 0.4, 0.3, 0.5],  # Classical: 稳定, 柔和
        [0.8, 0.9, 0.9, 0.5, 0.3],  # Electronic: 快节奏, 高频亮度
    ])

    # 计算相似度
    scores = np.exp(-np.linalg.norm(W - X, axis=1))
    scores /= np.sum(scores)

    style_result = {STYLE_LABELS[i]: float(scores[i]) for i in range(len(STYLE_LABELS))}
    top_style = STYLE_LABELS[int(np.argmax(scores))]

    # 可视化风格分布
    plt.figure(figsize=(6, 3))
    plt.bar(style_result.keys(), style_result.values(), color='mediumseagreen')
    plt.xticks(rotation=25)
    plt.title("🎸 音乐风格分布估计")
    plt.tight_layout()
    plt.show()

    print(f"🎯 推测音乐风格：{top_style}")
    return top_style, style_result


if __name__ == "__main__":
    import json, os
    if not os.path.exists("../../test_music_features.json"):
        raise FileNotFoundError("未找到 test_music_features.json，请先运行 feature_extract.py")

    with open("../../test_music_features.json", "r", encoding="utf-8") as f:
        features = json.load(f)

    analyze_style(features)
