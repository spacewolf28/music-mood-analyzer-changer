import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
import json

# ✅ 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False

def extract_features(file_path):
    # 加载音频
    y, sr = librosa.load(file_path, sr=None, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"采样率: {sr}, 音频时长: {duration:.2f}s")

    # 节奏（BPM）
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)

    # 能量（RMS）
    rms = librosa.feature.rms(y=y)[0]

    # 音色亮度（Spectral Centroid）
    spectral_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]

    # 调式特征（Chroma）
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    # 打印核心特征
    print(f"节奏 (Tempo): {tempo:.2f} BPM")
    print(f"平均能量 (RMS): {np.mean(rms):.4f}")
    print(f"平均亮度 (Spectral Centroid): {np.mean(spectral_centroid):.2f}")

    # 可视化波形与特征
    plt.figure(figsize=(10, 5))
    plt.subplot(2, 1, 1)
    plt.title("音频波形 Waveform")
    librosa.display.waveshow(y, sr=sr, alpha=0.5)
    plt.xlabel("时间 (s)")
    plt.ylabel("振幅")

    plt.subplot(2, 1, 2)
    plt.title("能量与亮度 Energy & Brightness")
    plt.plot(rms, label='RMS (能量)')
    plt.plot(spectral_centroid / np.max(spectral_centroid), label='亮度(归一化)')
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 返回字典数据
    return {
        "tempo": round(float(tempo), 2),
        "rms": round(float(np.mean(rms)), 4),
        "brightness": round(float(np.mean(spectral_centroid)), 2),
        "chroma": np.round(np.mean(chroma, axis=1), 4).tolist()
    }

if __name__ == "__main__":
    music_path = "test_music.wav"
    features = extract_features(music_path)

    # 输出 JSON 文件
    output_name = music_path.replace(".wav", "_features.json")
    with open(output_name, "w", encoding="utf-8") as f:
        json.dump(features, f, ensure_ascii=False, indent=4)

    print(f"\n✅ 提取完成！已保存为 {output_name}")
