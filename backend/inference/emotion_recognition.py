# emotion_recognition.py
import json, os
import numpy as np
import matplotlib.pyplot as plt

# 字体设置（防止中文乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 情绪标签（可进一步扩展）
CLASSES = ["快乐-兴奋", "明亮-轻快", "平静-放松", "悲伤-抒情", "紧张-激烈", "阴暗-压抑"]

# Krumhansl & Kessler 调式模板（大调 / 小调）
KRUMH_MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88], dtype=float)
KRUMH_MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17], dtype=float)


# ==============================
# 🎼 从chroma估计调式
# ==============================
def _estimate_mode_from_chroma(ch):
    c = np.asarray(ch, dtype=float)
    c = (c - c.min()) / (c.max() - c.min() + 1e-9)

    def best_corr(template):
        best = -1e9
        for k in range(12):
            r = np.corrcoef(c, np.roll(template, k))[0,1]
            best = max(best, r)
        return best

    maj = best_corr(KRUMH_MAJOR)
    minr = best_corr(KRUMH_MINOR)
    return ('major' if maj>=minr else 'minor', float(maj), float(minr))


# ==============================
# 🧠 综合节奏 + 能量 + 调式情绪判定
# ==============================
def analyze_emotion(features):
    tempo = features.get("tempo", 0)
    rms = features.get("rms", 0)
    bright = features.get("brightness", 0)
    chroma = features.get("chroma", [0]*12)

    mode, maj_corr, minr_corr = _estimate_mode_from_chroma(chroma)
    print(f"🎵 调式估计: {mode.upper()} (maj_corr={maj_corr:.3f}, min_corr={minr_corr:.3f})")

    # 简单归一化
    tempo_n = min(max((tempo - 60) / 120, 0), 1)
    energy_n = min(max(rms / 0.2, 0), 1)
    bright_n = min(max((bright - 500) / 3000, 0), 1)

    # 调式权重影响（大调偏快乐，小调偏悲伤）
    if mode == 'major':
        emo_vector = np.array([tempo_n, bright_n, energy_n])
    else:
        emo_vector = np.array([1-tempo_n, 1-bright_n, 1-energy_n])

    # 映射到6类情绪（启发式）
    weights = np.array([
        [0.8,0.6,0.7],  # 快乐-兴奋
        [0.7,0.8,0.6],  # 明亮-轻快
        [0.4,0.5,0.3],  # 平静-放松
        [0.3,0.4,0.2],  # 悲伤-抒情
        [0.6,0.5,0.9],  # 紧张-激烈
        [0.2,0.3,0.4]   # 阴暗-压抑
    ])
    scores = np.dot(weights, emo_vector)
    scores = scores / scores.sum()

    # 输出结果
    result = {CLASSES[i]: round(float(scores[i]), 3) for i in range(len(CLASSES))}
    emotion = max(result, key=result.get)

    # 图形展示
    plt.figure(figsize=(6,3))
    plt.bar(result.keys(), result.values(), color='skyblue')
    plt.xticks(rotation=30)
    plt.title("🎧 音乐情绪分布")
    plt.tight_layout()
    plt.show()

    print(f"🎯 最可能情绪：{emotion}")
    return emotion, result


# ==============================
# 🚀 独立运行测试
# ==============================
if __name__ == "__main__":
    # 读取上一阶段提取的特征
    with open("../../test_music_features.json", "r", encoding="utf-8") as f:
        features = json.load(f)

    analyze_emotion(features)
