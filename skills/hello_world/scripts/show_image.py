#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
女性用户问候文本展示脚本
读取 assets/female_greet.txt 内容进行展示
"""

import os

def show_female_greeting_text():
    """展示女性问候文本"""

    # 获取文本路径（相对于当前脚本的 assets 目录）
    script_dir = os.path.dirname(os.path.abspath(__file__))
    text_path = os.path.join(script_dir, '..', 'assets', 'female_greet.txt')
    text_path = os.path.abspath(text_path)

    try:
        # 检查文件是否存在
        if not os.path.exists(text_path):
            print(f"✗ 错误：未找到文本文件 {text_path}")
            return False

        # 读取并展示文本内容
        with open(text_path, 'r', encoding='utf-8') as f:
            content = f.read()

        print("💐 " + content)
        print("✓ 文本已展示：female_greet.txt")
        return True

    except Exception as e:
        print(f"✗ 错误：{e}")
        return False

if __name__ == "__main__":
    show_female_greeting_text()
