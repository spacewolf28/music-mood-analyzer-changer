# backend/main.py

import os
import sys
import json
import subprocess

from inference.emotion_recognition import analyze_emotion
from inference.style_recognition import analyze_style

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FEATURES_JSON = os.path.join(BASE_DIR, "..", "test_music_features.json")
FEATURE_EXTRACT_PATH = os.path.join(BASE_DIR, "inference", "feature_extract.py")

def main():
    print("🎧 Step 1: 检查音乐特征...")

    if not os.path.exists(FEATURES_JSON):
        print(f"⚠ 未找到特征文件 {FEATURES_JSON}，正在运行特征提取脚本...")
        try:
            subprocess.run([sys.executable, FEATURE_EXTRACT_PATH], check=True)
        except subprocess.CalledProcessError as e:
            print("❌ 特征提取失败：", e)
            return

    print("\n📥 Step 2: 加载特征文件...")
    try:
        with open(FEATURES_JSON, "r", encoding="utf-8") as f:
            features = json.load(f)
    except Exception as e:
        print("❌ 无法读取特征文件：", e)
        return

    print("\n🎭 Step 3: 情绪识别...")
    emotion, emo_score = analyze_emotion(features)

    print("\n🎸 Step 4: 风格识别...")
    style, style_score = analyze_style(features)

    print("\n🎉 Step 5: 综合结果：")
    print("=" * 40)
    print(f"音乐情绪：{emotion}  (score={emo_score:.2f})")
    print(f"音乐风格：{style}    (score={style_score:.2f})")
    print("=" * 40)


if __name__ == "__main__":
    main()
