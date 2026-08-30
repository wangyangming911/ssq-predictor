# 双色球智能分析预测系统

基于近五年（2021-08-30 ~ 2026-08-30）中国福利彩票双色球公开开奖数据的统计分析、机器学习建模与桌面可视化项目。

> ⚠️ **重要声明**：本项目仅供个人学习与算法研究，**不构成任何购彩/投资建议**。
> 双色球是独立均匀随机事件，经严格回测验证，**任何模型的命中率都与随机选择无异**（红球命中≥3 约 5.77%、蓝球约 6.25%），不存在任何"高置信预测"。

## 项目结构

```
ssq_project/
├── data/
│   ├── ssq_history.csv              # 近五年原始数据（754 期）
│   ├── ssq_history_2016_2020.csv    # 更早数据（外部验证用，745 期）
│   ├── model.pkl                    # 定版模型（RF/XGB/HMM/频次）
│   └── lstm.pt                      # LSTM 权重
├── src/
│   ├── scraper.py                   # 数据采集（官网公开接口）
│   ├── analysis.py                  # 数据分析与特征工程
│   ├── model.py                     # 模型构建与客观回测
│   ├── external_validate.py         # 外部反推验证
│   ├── predict.py                   # 预测与守号方案
│   ├── feishu_sync.py               # 飞书云文档同步（预留凭证）
│   ├── report.py                    # 模型报告与图表生成
│   ├── gui.py                       # 桌面 GUI（PyQt6）
│   ├── make_icon.py                 # 生成霓虹科技风图标 icon.ico
│   └── make_shortcut.py             # 创建桌面快捷方式（固定图标）
├── assets/
│   ├── icon.ico                     # 程序图标（多尺寸）
│   └── icon_preview.png             # 图标预览
├── reports/
│   ├── analysis_report.md           # 统计分析报告
│   ├── backtest_results.json        # 回测结果
│   ├── model_report.md              # 模型报告
│   ├── prediction_results.json      # 预测与守号结果
│   └── backtest_charts.png          # 回测对比图
├── docs/
│   ├── user_manual.md               # 用户手册
│   └── user_manual.pdf              # 用户手册 PDF
├── config/
│   └── feishu_config.example.json   # 飞书凭证模板
├── logs/                            # 运行日志
└── requirements.txt
```

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 采集数据（已内置，可重新抓取）
python src/scraper.py

# 3. 数据分析
python src/analysis.py

# 4. 模型回测
python src/model.py
python src/external_validate.py

# 5. 生成预测
python src/predict.py

# 6. 启动桌面程序
python src/gui.py
```

## 打包为 EXE 与桌面安装

### 生成桌面程序

```bash
python src/make_icon.py              # 生成 assets/icon.ico（霓虹双球图标）
python -m PyInstaller lottery_predictor.spec --noconfirm   # 打包为单文件 EXE（已嵌入图标）
```

打包产物为 `dist/lottery_predictor.exe`（自包含，历史数据已内置，无需 Python 环境）。

### 安装到桌面（快捷方式 + 固定图标）

1. 将 `lottery_predictor.exe` 放入桌面目录（如 `桌面\双色球智能分析预测系统\`）。
2. 运行 `python src/make_shortcut.py`，在桌面生成「双色球智能分析预测系统」快捷方式，图标固定为内置霓虹图标。

> 说明：图标已通过 `icon=` 参数嵌入 EXE 本体，因此资源管理器、任务栏、开始菜单、快捷方式显示一致。

## 核心结论（客观、非虚报）

| 模型 | 红球命中≥3成功率 | 蓝球命中率 | 综合分 |
|---|---|---|---|
| 随机基准 | 6.00% | 5.33% | 5.80% |
| 频次模型 | 4.00% | 5.33% | 4.40% |
| 马尔可夫 | 2.67% | 5.33% | 3.47% |
| 随机森林 | 7.33% | 5.33% | 6.73% |
| XGBoost | 6.67% | 3.33% | 5.67% |
| LSTM | 4.00% | 3.33% | 3.80% |
| HMM | 4.67% | 5.33% | 4.87% |
| **理论随机基准** | **5.77%** | **6.25%** | **—** |

外部验证（2016-2020 未见数据）同样在 4.97%~6.44% 区间，与随机持平。

**结论**：双色球开奖通过卡方检验、游程检验、自相关分析，均支持"独立均匀随机"。任何机器学习模型都无法超越随机基准，这是数学事实而非模型能力问题。本项目的价值在于**完整的数据工程、严谨的建模流程与诚实的结果呈现**。

## 免责声明

- 数据来源为中国福利彩票官网公开开奖公告，采集遵守访问频率限制。
- 所有预测与守号方案仅为算法演示，命中率与随机无异，**请勿据此购彩**。
