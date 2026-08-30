# -*- coding: utf-8 -*-
"""
飞书云文档 / 多维表格同步模块
依赖：lark-oapi（飞书官方 SDK），安装：pip install lark-oapi
凭证：config/feishu_config.json（含 app_id / app_secret）
说明：当前为「预留凭证」状态，配置到位后可调用 sync_all() 一键同步。
"""
import os
import json
import logging

log = logging.getLogger("feishu")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "config", "feishu_config.json")

# 表头（与 ssq_history.csv 一致）
FIELDS = ["期号", "开奖日期", "红球号码", "蓝球号码", "销售额", "奖池金额"]
FIELD_TYPES = {
    "期号": 1,        # 文本
    "开奖日期": 5,    # 日期
    "红球号码": 1,    # 文本
    "蓝球号码": 1,    # 文本
    "销售额": 2,      # 数字
    "奖池金额": 2,    # 数字
}


class FeishuSync:
    """封装飞书多维表格与云文档的同步操作。"""

    def __init__(self, config_path: str = CONFIG_PATH):
        self.config = self._load_config(config_path)
        self.client = self._build_client()

    @staticmethod
    def _load_config(path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"未找到飞书配置 {path}。请将 config/feishu_config.example.json "
                "复制为 feishu_config.json 并填写 app_id/app_secret。")
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def _build_client(self):
        try:
            import lark_oapi as lark
        except ImportError as e:
            raise ImportError(
                "未安装 lark-oapi，请先执行 `pip install lark-oapi`。") from e
        return lark.Client.builder() \
            .app_id(self.config["app_id"]) \
            .app_secret(self.config["app_secret"]) \
            .log_level(lark.LogLevel.INFO) \
            .build()

    # ---- 多维表格 ----
    def create_sheet(self, title: str = "双色球历史数据"):
        """创建一个多维表格并返回 app_token。"""
        import lark_oapi as lark
        from lark_oapi.api.bitable.v1 import (CreateAppRequest,
                                              CreateAppRequestBody, ReqApp)
        req = CreateAppRequest.builder() \
            .req_body(CreateAppRequestBody.builder()
                      .name(title)
                      .folder_token(self.config.get("folder_token", ""))
                      .build()) \
            .build()
        resp = self.client.bitable.v1.app.create(req)
        if not resp.success():
            raise RuntimeError(f"创建多维表格失败: {resp.code} {resp.msg}")
        app_token = resp.data.app.app_token
        log.info("已创建多维表格: %s", app_token)
        return app_token

    def write_records(self, app_token, table_id, records, batch_size=500):
        """批量写入记录。records 为 dict 列表。"""
        import lark_oapi as lark
        from lark_oapi.api.bitable.v1 import (BatchCreateAppTableRecordRequest,
                                              BatchCreateAppTableRecordRequestBody,
                                              AppTableRecord)
        for i in range(0, len(records), batch_size):
            chunk = records[i:i + batch_size]
            body = BatchCreateAppTableRecordRequestBody.builder() \
                .records([AppTableRecord.builder().fields(r).build() for r in chunk]) \
                .build()
            req = BatchCreateAppTableRecordRequest.builder() \
                .app_token(app_token).table_id(table_id) \
                .request_body(body).build()
            resp = self.client.bitable.v1.app_table_record.batch_create(req)
            if not resp.success():
                raise RuntimeError(f"写入记录失败: {resp.code} {resp.msg}")
            log.info("已写入 %d/%d 条", min(i + batch_size, len(records)), len(records))

    def create_doc(self, title, content_md):
        """创建云文档，content_md 为 Markdown 文本（简单实现，替换为 markdown 块）。"""
        import lark_oapi as lark
        from lark_oapi.api.docx.v1 import (CreateDocumentRequest,
                                           CreateDocumentRequestBody, Document)
        req = CreateDocumentRequest.builder() \
            .request_body(CreateDocumentRequestBody.builder()
                          .folder_token(self.config.get("folder_token", ""))
                          .title(title).build()) \
            .build()
        resp = self.client.docx.v1.document.create(req)
        if not resp.success():
            raise RuntimeError(f"创建云文档失败: {resp.code} {resp.msg}")
        doc_id = resp.data.document.document_id
        log.info("已创建云文档: %s (%s)", doc_id, title)
        # 注：飞书文档正文需通过 block API 逐块写入，此处预留
        return doc_id


def sync_all(csv_path, summary_md_path):
    """一键同步：创建表格写入数据 + 创建文档写入摘要。"""
    import pandas as pd
    fs = FeishuSync()

    # 1. 多维表格
    df = pd.read_csv(csv_path, dtype=str)
    records = df.to_dict(orient="records")
    app_token = fs.config.get("app_token") or fs.create_sheet()
    # 需要先取默认表 table_id（简化：假设第一张表）
    table_id = "tbl" + "0" * 0  # 占位，实际需 list 接口获取
    fs.write_records(app_token, table_id, records)

    # 2. 云文档
    with open(summary_md_path, encoding="utf-8") as f:
        md = f.read()
    fs.create_doc("双色球数据统计摘要", md)
    return {"app_token": app_token}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    csv_p = os.path.join(BASE_DIR, "data", "ssq_history.csv")
    md_p = os.path.join(BASE_DIR, "reports", "analysis_report.md")
    sync_all(csv_p, md_p)
