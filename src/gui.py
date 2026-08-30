# -*- coding: utf-8 -*-
"""
双色球智能分析预测系统 —— 桌面 GUI（PyQt6，暗色霓虹科技感）
功能：历史趋势图、一键预测、守号/投注方案、日期回看、导出报告。
免责：仅供学习研究，不构成购彩建议；双色球为随机事件。
"""
import os
import sys
import json
import pickle

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
# 中文字体（避免图表标题显示为方块）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QTabWidget, QFrame, QDialog, QDialogButtonBox, QDateEdit,
    QMessageBox, QFileDialog, QTextEdit, QSplitter, QScrollArea,
)
from PyQt6.QtCore import Qt, QTimer, QDate, QPropertyAnimation, QEasingCurve, pyqtProperty
from PyQt6.QtGui import QPainter, QColor, QRadialGradient, QFont, QBrush, QPen

import predict as PRED

BASE_DIR = PRED.resource_base()
DATA_PATH = os.path.join(BASE_DIR, "data", "ssq_history.csv")
MODEL_PATH = os.path.join(BASE_DIR, "data", "model.pkl")

# ---------- 配色 ----------
BG = "#0b0f1e"
PANEL = "#141a2e"
ACCENT_CYAN = "#00e5ff"
ACCENT_PURPLE = "#b388ff"
TEXT = "#e6f1ff"
TEXT_DIM = "#8aa0c0"
RED_BALL = "#ff4d6d"
BLUE_BALL = "#3d8bff"

QSS = f"""
QMainWindow, QWidget {{ background-color: {BG}; color: {TEXT}; }}
QFrame#panel {{ background-color: {PANEL}; border: 1px solid #2a3650; border-radius: 14px; }}
QLabel#title {{ font-size: 26px; font-weight: bold; color: {TEXT};
    background: transparent; }}
QLabel#subtitle {{ color: {TEXT_DIM}; font-size: 12px; background: transparent; }}
QLabel#cardTitle {{ font-size: 15px; font-weight: bold; color: {ACCENT_CYAN};
    background: transparent; }}
QLabel#hint {{ color: {TEXT_DIM}; font-size: 12px; background: transparent; }}
QPushButton {{ background-color: #1c2740; color: {TEXT}; border: 1px solid {ACCENT_CYAN};
    border-radius: 10px; padding: 10px 18px; font-size: 14px; }}
QPushButton:hover {{ background-color: #27355a; border-color: {ACCENT_PURPLE}; }}
QPushButton#primary {{ background-color: qlineargradient(x1:0,y1:0,x2:1,y2:1,
    stop:0 #0055ff, stop:1 #7a2dff); border: none; font-weight: bold; }}
QPushButton#primary:hover {{ background-color: qlineargradient(x1:0,y1:0,x2:1,y2:1,
    stop:0 #1a6bff, stop:1 #9b4dff); }}
QTabWidget::pane {{ border: 1px solid #2a3650; border-radius: 10px; background: {PANEL}; }}
QTabBar::tab {{ background: #1c2740; color: {TEXT_DIM}; padding: 8px 16px; }}
QTabBar::tab:selected {{ color: {ACCENT_CYAN}; border-bottom: 2px solid {ACCENT_CYAN}; }}
QDateEdit {{ background: #1c2740; color: {TEXT}; border: 1px solid #2a3650;
    border-radius: 6px; padding: 4px; }}
QTextEdit {{ background: #0f1426; color: {TEXT}; border: 1px solid #2a3650;
    border-radius: 8px; }}
QScrollArea {{ border: none; }}
"""


class BallWidget(QWidget):
    """霓虹数字球：径向渐变 + 光晕。"""
    def __init__(self, number, color, size=52, parent=None):
        super().__init__(parent)
        self.number = number
        self.color = QColor(color)
        self.setFixedSize(size, size)
        self._scale = 1.0

    def _glow(self):
        return self._scale

    def _set_glow(self, v):
        self._scale = v
        self.update()

    glow = pyqtProperty(float, fget=_glow, fset=_set_glow)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = self.width()
        c = s / 2
        r = s / 2 - 4
        # 光晕
        glow = QRadialGradient(c, c, r + 6)
        gc = QColor(self.color)
        gc.setAlpha(80)
        glow.setColorAt(0, gc)
        glow.setColorAt(1, QColor(0, 0, 0, 0))
        p.setBrush(QBrush(glow))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(int(c - r - 6), int(c - r - 6), int(2 * (r + 6)), int(2 * (r + 6)))
        # 球体
        grad = QRadialGradient(c - r * 0.35, c - r * 0.35, r * 1.4)
        grad.setColorAt(0, QColor("#ffffff"))
        grad.setColorAt(0.25, self.color)
        grad.setColorAt(1, QColor(self.color).darker(180))
        p.setBrush(QBrush(grad))
        p.setPen(QPen(QColor(self.color).lighter(130), 1))
        p.drawEllipse(int(c - r), int(c - r), int(2 * r), int(2 * r))
        # 数字
        f = QFont("Arial", int(r * 0.55), QFont.Weight.Bold)
        p.setFont(f)
        p.setPen(QColor("#ffffff"))
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, f"{self.number:02d}")


class MplCanvas(FigureCanvasQTAgg):
    def __init__(self, width=5, height=4):
        self.fig = Figure(figsize=(width, height), facecolor=PANEL)
        super().__init__(self.fig)
        self.setStyleSheet(f"background:{PANEL};")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("双色球智能分析预测系统")
        self.resize(1180, 760)
        self.df = self._load_data()
        self.model_loaded = False
        self._init_model()
        self._build_ui()
        self._draw_charts()
        self._do_predict()

    # ---------- 数据/模型 ----------
    def _load_data(self):
        df = pd.read_csv(DATA_PATH, dtype=str)
        df["红球"] = df["红球号码"].str.split(",").apply(lambda x: [int(n) for n in x])
        df["蓝球"] = df["蓝球号码"].astype(int)
        df["日期"] = pd.to_datetime(df["开奖日期"])
        return df

    def _init_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.bundle = pickle.load(f)
                self.model_loaded = True
            except Exception as e:  # noqa: BLE001
                self.bundle = None
                print("模型加载失败:", e)

    # ---------- UI ----------
    def _build_ui(self):
        self.setStyleSheet(QSS)
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 18, 18, 18)
        root.setSpacing(14)

        # 标题
        title = QLabel("双色球智能分析预测系统")
        title.setObjectName("title")
        sub = QLabel("基于近五年历史数据的统计分析与学习研究 · 不构成购彩建议")
        sub.setObjectName("subtitle")
        root.addWidget(title)
        root.addWidget(sub)

        # 主体 splitter
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # 左：图表
        left = QFrame()
        left.setObjectName("panel")
        lv = QVBoxLayout(left)
        lv.setContentsMargins(12, 12, 12, 12)
        self.tabs = QTabWidget()
        self.tabs.addTab(self._make_canvas("sum"), "和值趋势")
        self.tabs.addTab(self._make_canvas("freq"), "红球频次")
        self.tabs.addTab(self._make_canvas("blue"), "蓝球频次")
        lv.addWidget(self.tabs)
        splitter.addWidget(left)

        # 右：预测卡片
        right = QFrame()
        right.setObjectName("panel")
        rv = QVBoxLayout(right)
        rv.setContentsMargins(16, 16, 16, 16)
        rv.setSpacing(12)
        self.card_title = QLabel("⚡ 最新预测（下一期）")
        self.card_title.setObjectName("cardTitle")
        rv.addWidget(self.card_title)
        self.red_row = QHBoxLayout()
        self.red_row.setSpacing(10)
        rv.addLayout(self.red_row)
        self.blue_row = QHBoxLayout()
        rv.addLayout(self.blue_row)
        self.pred_info = QLabel("")
        self.pred_info.setObjectName("hint")
        self.pred_info.setWordWrap(True)
        rv.addWidget(self.pred_info)
        self.status = QLabel("")
        self.status.setObjectName("hint")
        rv.addWidget(self.status)
        rv.addStretch(1)
        splitter.addWidget(right)
        splitter.setSizes([640, 460])

        # 底部按钮
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        self.btn_predict = QPushButton("⚡ 一键预测")
        self.btn_predict.setObjectName("primary")
        self.btn_predict.clicked.connect(self._do_predict)
        self.btn_bet = QPushButton("💰 投注分配（10元）")
        self.btn_bet.clicked.connect(self._show_bets)
        self.btn_date = QPushButton("📅 日期回看")
        self.btn_date.clicked.connect(self._show_history)
        self.btn_export = QPushButton("📤 导出报告")
        self.btn_export.clicked.connect(self._export_report)
        for b in (self.btn_predict, self.btn_bet, self.btn_date, self.btn_export):
            btn_row.addWidget(b)
        root.addLayout(btn_row)

    def _make_canvas(self, key):
        c = MplCanvas()
        setattr(self, f"canvas_{key}", c)
        return c

    # ---------- 图表 ----------
    def _draw_charts(self):
        self._plot_sum()
        self._plot_freq()
        self._plot_blue()

    def _style_ax(self, ax):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color("#2a3650")
        ax.tick_params(colors=TEXT_DIM, labelsize=8)
        ax.yaxis.label.set_color(TEXT_DIM)
        ax.title.set_color(TEXT)

    def _plot_sum(self):
        ax = self.canvas_sum.fig.add_subplot(111)
        self.canvas_sum.fig.clear()
        ax = self.canvas_sum.fig.add_subplot(111)
        sums = np.array(self.df["红球"].tolist()).sum(axis=1)
        x = np.arange(len(sums))
        ax.plot(x, sums, color=ACCENT_CYAN, lw=1.2, label="和值")
        ax.plot(x, pd.Series(sums).rolling(30).mean(), color=ACCENT_PURPLE,
                lw=1.6, label="30期均线")
        ax.axhline(102, color="#ffcc00", ls="--", lw=0.8, label="理论均值102")
        ax.set_title("和值走势")
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT_DIM)
        self._style_ax(ax)
        self.canvas_sum.draw()

    def _plot_freq(self):
        self.canvas_freq.fig.clear()
        ax = self.canvas_freq.fig.add_subplot(111)
        m = np.zeros((len(self.df), 33))
        for i, r in enumerate(self.df["红球"]):
            for n in r:
                m[i, n - 1] = 1
        freq = m.sum(axis=0)
        colors = [ACCENT_CYAN if i < np.argmax(freq) + 1 else ACCENT_PURPLE for i in range(33)]
        ax.bar(range(1, 34), freq, color=ACCENT_PURPLE, alpha=0.85)
        ax.set_title("红球出现频次（1~33）")
        self._style_ax(ax)
        self.canvas_freq.draw()

    def _plot_blue(self):
        self.canvas_blue.fig.clear()
        ax = self.canvas_blue.fig.add_subplot(111)
        freq = self.df["蓝球"].value_counts().reindex(range(1, 17), fill_value=0)
        ax.bar(range(1, 17), freq.values, color=ACCENT_CYAN, alpha=0.85)
        ax.set_title("蓝球出现频次（1~16）")
        self._style_ax(ax)
        self.canvas_blue.draw()

    # ---------- 预测 ----------
    def _do_predict(self):
        red6, blue1, _, _ = PRED.predict_next(self.df)
        self._set_balls(red6, blue1)
        self.pred_info.setText(
            f"红球：{', '.join(f'{n:02d}' for n in red6)}\n蓝球：{blue1:02d}\n\n"
            "⚠️ 说明：彩票为独立随机事件，本预测仅为基于历史频次的统计参考，"
            "命中率与随机选择无异，不构成购彩建议。")
        self.status.setText(
            f"数据 {len(self.df)} 期 · {'模型已加载' if self.model_loaded else '模型未加载'} · "
            f"最新期号 {self.df['期号'].iloc[-1]}")

    def _set_balls(self, red6, blue1, animate=True):
        # 清空
        while self.red_row.count():
            it = self.red_row.takeAt(0)
            w = it.widget()
            if w:
                w.deleteLater()
        while self.blue_row.count():
            it = self.blue_row.takeAt(0)
            w = it.widget()
            if w:
                w.deleteLater()
        self.balls = []
        for n in red6:
            b = BallWidget(n, RED_BALL)
            self.red_row.addWidget(b)
            self.balls.append(b)
        self.blue_ball = BallWidget(blue1, BLUE_BALL)
        lbl = QLabel("蓝球")
        lbl.setObjectName("cardTitle")
        self.blue_row.addWidget(lbl)
        self.blue_row.addWidget(self.blue_ball)
        self.blue_row.addStretch(1)
        if animate:
            for b in self.balls + [self.blue_ball]:
                anim = QPropertyAnimation(b, b"glow", self)
                anim.setDuration(500)
                anim.setStartValue(0.3)
                anim.setEndValue(1.0)
                anim.setEasingCurve(QEasingCurve.Type.OutBack)
                anim.start()

    # ---------- 投注分配 ----------
    def _show_bets(self):
        red_score, blue_score = PRED.score_numbers(self.df)
        shouhao = PRED.generate_shouhao(red_score, blue_score, k=10)
        red6, blue1, _, _ = PRED.predict_next(self.df)
        dlg = BetDialog(red6, blue1, shouhao, self)
        dlg.exec()

    # ---------- 日期回看 ----------
    def _show_history(self):
        dlg = HistoryDialog(self.df, self)
        dlg.exec()

    # ---------- 导出报告 ----------
    def _export_report(self):
        path, _ = QFileDialog.getSaveFileName(
            self, "导出报告", os.path.join(BASE_DIR, "reports", "预测报告.png"),
            "PNG 图片 (*.png);;文本 (*.txt)")
        if not path:
            return
        try:
            if path.lower().endswith(".txt"):
                self._export_txt(path)
            else:
                self.canvas_sum.fig.savefig(path, dpi=150, facecolor=PANEL)
            QMessageBox.information(self, "成功", f"报告已导出：\n{path}")
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, "失败", str(e))

    def _export_txt(self, path):
        red6, blue1, _, _ = PRED.predict_next(self.df)
        with open(path, "w", encoding="utf-8") as f:
            f.write("双色球智能分析预测报告\n")
            f.write(f"数据期数：{len(self.df)}\n")
            f.write(f"最新期号：{self.df['期号'].iloc[-1]}\n")
            f.write(f"下一期推荐：红 {', '.join(f'{n:02d}' for n in red6)} 蓝 {blue1:02d}\n")
            f.write("\n（仅供学习研究，不构成购彩建议）\n")


class BetDialog(QDialog):
    def __init__(self, red6, blue1, shouhao, parent=None):
        super().__init__(parent)
        self.setWindowTitle("投注分配方案（10元 = 5注）")
        self.resize(520, 460)
        self.setStyleSheet(QSS)
        v = QVBoxLayout(self)
        te = QTextEdit()
        te.setReadOnly(True)
        lines = ["<b style='color:#00e5ff'>投注分配（10元 = 5注，每注2元）</b><br>"]
        # 3 注当期预测
        bets = [("当期预测", red6, blue1)]
        import numpy as np
        rng = np.random.RandomState(2027)
        for _ in range(2):
            r = red6.copy()
            r[rng.randint(0, 6)] = int(rng.choice([x for x in range(1, 34) if x not in r]))
            r = sorted(r)
            bets.append(("当期预测(微调)", r, blue1))
        for i in range(2):
            r, b = shouhao[i]
            bets.append(("守号组合", list(r), b))
        for i, (tp, r, b) in enumerate(bets, 1):
            lines.append(
                f"<span style='color:#e6f1ff'>注{i}</span> "
                f"<span style='color:#8aa0c0'>[{tp}]</span> "
                f"红 <b style='color:#ff4d6d'>{', '.join(f'{n:02d}' for n in r)}</b> "
                f"蓝 <b style='color:#3d8bff'>{b:02d}</b><br>")
        lines.append("<br><span style='color:#8aa0c0'>中奖期望：单注理论期望约 0.94 元，"
                     "长期回报率约 46.9%（负期望）。仅供参考。</span>")
        te.setHtml("".join(lines))
        v.addWidget(te)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)


class HistoryDialog(QDialog):
    def __init__(self, df, parent=None):
        super().__init__(parent)
        self.df = df
        self.setWindowTitle("日期回看历史开奖")
        self.resize(420, 260)
        self.setStyleSheet(QSS)
        v = QVBoxLayout(self)
        v.addWidget(QLabel("选择日期（将显示该日期或之前最近一期开奖）："))
        self.date = QDateEdit(QDate.currentDate())
        self.date.setCalendarPopup(True)
        v.addWidget(self.date)
        self.result = QTextEdit()
        self.result.setReadOnly(True)
        v.addWidget(self.result)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)
        self.date.dateChanged.connect(self._lookup)
        self._lookup()

    def _lookup(self):
        d = self.date.date().toString("yyyy-MM-dd")
        sub = self.df[self.df["日期"] <= pd.Timestamp(d)]
        if sub.empty:
            self.result.setPlainText("该日期之前无开奖记录。")
            return
        row = sub.iloc[-1]
        red = ", ".join(f"{n:02d}" for n in row["红球"])
        self.result.setHtml(
            f"期号：<b>{row['期号']}</b><br>"
            f"日期：{row['开奖日期']}<br>"
            f"红球：<b style='color:#ff4d6d'>{red}</b><br>"
            f"蓝球：<b style='color:#3d8bff'>{row['蓝球']:02d}</b>")


def main():
    from PyQt6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
