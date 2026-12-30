#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
文书模板模块

提供法律文书模板的管理和加载功能。
"""

from .template_manager import (
    DocumentTemplateManager,
    TemplateRegistry,
    get_template_manager
)

__all__ = [
    "DocumentTemplateManager",
    "TemplateRegistry",
    "get_template_manager",
]
