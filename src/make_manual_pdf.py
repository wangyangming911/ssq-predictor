# -*- coding: utf-8 -*-
"""
生成用户手册 PDF（reportlab，中文字体 STSong-Light）。
"""
import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                TableStyle, Preformatted)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE_DIR, "docs", "user_manual.pdf")

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))

styles = getSampleStyleSheet()
title = ParagraphStyle("t", parent=styles["Title"], fontName="STSong-Light",
                       textColor=colors.HexColor("#1a237e"), spaceAfter=6)
h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontName="STSong-Light",
                    textColor=colors.HexColor("#283593"), spaceBefore=12, spaceAfter=6)
body = ParagraphStyle("b", parent=styles["Normal"], fontName="STSong-Light",
                      fontSize=10.5, leading=16, spaceAfter=4)
code = ParagraphStyle("c", parent=styles["Code"], fontName="STSong-Light",
                      fontSize=9, textColor=colors.HexColor("#222222"),
                      backColor=colors.HexColor("#f0f0f0"), borderPadding=5)


def build():
    doc = SimpleDocTemplate(OUT, pagesize=A4, topMargin=20 * mm,
                            bottomMargin=18 * mm, leftMargin=20 * mm, rightMargin=20 * mm)
    story = []
    story.append(Paragraph("双色球智能分析预测系统 · 用户手册", title))
    story.append(Paragraph("版本 1.0 · 仅供学习与算法研究 · 不构成购彩建议", body))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. 软件简介", h2))
    story.append(Paragraph(
        "本系统基于近五年双色球历史开奖数据，提供数据分析、趋势可视化、模型回测与预测演示功能，"
        "采用暗色霓虹科技感界面。", body))
    story.append(Paragraph(
        "⚠ 双色球为独立均匀随机事件，经严格回测验证，任何模型的预测命中率都与随机选择无异，"
        "本软件如实呈现该结论。", body))

    story.append(Paragraph("2. 安装与启动", h2))
    story.append(Paragraph("2.1 环境要求：Windows 10/11，Python 3.10+", body))
    story.append(Paragraph("2.2 安装依赖：", body))
    story.append(Preformatted("pip install -r requirements.txt", code))
    story.append(Paragraph("2.3 启动程序：", body))
    story.append(Preformatted("python src/gui.py", code))

    story.append(Paragraph("3. 功能说明", h2))
    story.append(Paragraph("3.1 一键预测：点击底部按钮，右侧卡片以动画展示下一期推荐号码"
                           "（6 红球 + 1 蓝球）。", body))
    story.append(Paragraph("3.2 投注分配：弹出 5 注分配方案（3 注当期预测 + 2 注守号），"
                           "附中奖期望说明（单注期望约 0.94 元，长期负期望）。", body))
    story.append(Paragraph("3.3 日期回看：选择日期，查看该日期或之前最近一期开奖。", body))
    story.append(Paragraph("3.4 导出报告：导出 PNG 趋势图或文本预测摘要。", body))
    story.append(Paragraph("3.5 趋势图表：和值趋势 / 红球频次 / 蓝球频次三个标签页。", body))

    story.append(Paragraph("4. 命令行使用", h2))
    story.append(Preformatted(
        "python src/scraper.py   # 采集数据\n"
        "python src/analysis.py  # 分析报告\n"
        "python src/model.py     # 模型回测\n"
        "python src/predict.py   # 预测与守号\n"
        "python src/report.py    # 模型报告", code))

    story.append(Paragraph("5. 核心结论（客观）", h2))
    tbl = Table([
        ["模型", "红球≥3成功率", "蓝球命中率"],
        ["随机基准", "6.00%", "5.33%"],
        ["随机森林", "7.33%", "5.33%"],
        ["XGBoost", "6.67%", "3.33%"],
        ["LSTM", "4.00%", "3.33%"],
        ["HMM", "4.67%", "5.33%"],
        ["理论随机值", "5.77%", "6.25%"],
    ])
    tbl.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "STSong-Light"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#283593")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
    ]))
    story.append(tbl)
    story.append(Spacer(1, 8))
    story.append(Paragraph("所有模型命中率均在随机基准附近波动，无法超越随机，印证双色球的随机性。", body))

    story.append(Paragraph("6. 免责声明", h2))
    story.append(Paragraph(
        "数据来源为中国福利彩票官网公开开奖公告，采集遵守访问频率限制。所有预测、守号方案、投注分配均为"
        "算法演示，请勿据此购彩，由此产生的任何损失本项目不承担责任。", body))

    doc.build(story)
    print(f"[手册] PDF -> {OUT}")


if __name__ == "__main__":
    build()
