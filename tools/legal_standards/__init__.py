#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
法律标准数据模块

包含各类法律计算所需的标准数据
"""

import os
import json

DATA_DIR = os.path.dirname(__file__)

def load_statute_of_limitations() -> dict:
    """加载诉讼时效数据"""
    with open(os.path.join(DATA_DIR, "statute_of_limitations.json"), "r", encoding="utf-8") as f:
        return json.load(f)

def load_damages_standards() -> dict:
    """加载赔偿标准数据"""
    with open(os.path.join(DATA_DIR, "damages_standards.json"), "r", encoding="utf-8") as f:
        return json.load(f)
