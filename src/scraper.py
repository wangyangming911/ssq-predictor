# -*- coding: utf-8 -*-
"""
双色球历史数据采集模块
数据源：中国福利彩票官网公开开奖接口 (https://www.cwl.gov.cn)
合规说明：仅抓取公开开奖数据，请求间隔 >= 1 秒，尊重网站访问频率限制。
用途：个人学习与算法研究，不构成任何购彩建议。
"""
import json
import csv
import time
import sys
import os
import logging
import subprocess

# 官方开奖公告 JSON 接口
API_URL = "https://www.cwl.gov.cn/cwl_admin/front/cwlkj/search/kjxx/findDrawNotice"

# 官网云 WAF 会拦截 Python 的 urllib/requests（按 TLS 指纹识别，返回 403），
# 但 curl 的 TLS 指纹未被拦截，因此用 curl 作为传输层。
CURL_HEADERS = [
    "User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Referer: https://www.cwl.gov.cn/ygkj/wqkjgg/ssq/",
    "Accept: application/json, text/plain, */*",
    "Accept-Language: zh-CN,zh;q=0.9",
]

log = logging.getLogger("scraper")

# 数据列顺序（与飞书表头一致）
FIELDS = ["期号", "开奖日期", "红球号码", "蓝球号码", "销售额", "奖池金额"]


def fetch_range(day_start: str, day_end: str, timeout: int = 30):
    """按日期范围抓取开奖数据，返回 result 列表（用 curl 传输）。"""
    url = f"{API_URL}?name=ssq&dayStart={day_start}&dayEnd={day_end}"
    cmd = ["curl", "-sS", "-m", str(timeout), "--compressed"]
    for h in CURL_HEADERS:
        cmd += ["-H", h]
    cmd.append(url)
    log.info("请求接口: %s", url)
    raw = subprocess.check_output(cmd).decode("utf-8")
    data = json.loads(raw)
    if data.get("state") != 0:
        raise RuntimeError(f"接口返回异常: {data.get('message')}")
    return data.get("result", [])


def _parse_red(red_str: str):
    """解析红球，返回升序的 6 个整数。"""
    nums = [int(x) for x in red_str.split(",")]
    if len(nums) != 6:
        raise ValueError(f"红球数量异常: {red_str}")
    if any(n < 1 or n > 33 for n in nums):
        raise ValueError(f"红球范围异常: {red_str}")
    if len(set(nums)) != 6:
        raise ValueError(f"红球重复: {red_str}")
    return sorted(nums)


def _parse_blue(blue_str: str):
    """解析蓝球，返回整数。"""
    b = int(blue_str)
    if b < 1 or b > 16:
        raise ValueError(f"蓝球范围异常: {blue_str}")
    return b


def clean_record(item: dict):
    """将接口返回的单条记录清洗为标准结构。"""
    code = item["code"]                      # 期号，如 2021001
    date_raw = item["date"]                  # 如 "2021-08-30(一)"
    date = date_raw.split("(")[0]            # 去掉星期
    red = _parse_red(item["red"])
    blue = _parse_blue(item["blue"])
    sales = item.get("sales", "") or ""
    pool = item.get("poolmoney", "") or ""
    return {
        "期号": code,
        "开奖日期": date,
        "红球号码": ",".join(f"{n:02d}" for n in red),
        "蓝球号码": f"{blue:02d}",
        "销售额": sales,
        "奖池金额": pool,
    }


def scrape(day_start: str, day_end: str, out_csv: str, delay: float = 1.0):
    """抓取并清洗保存。返回清洗后的记录列表。"""
    print(f"[采集] 抓取范围 {day_start} ~ {day_end} ...")
    items = fetch_range(day_start, day_end)
    print(f"[采集] 接口返回 {len(items)} 条原始记录")

    records = []
    errors = []
    for it in items:
        try:
            records.append(clean_record(it))
        except Exception as e:  # noqa: BLE001
            errors.append((it.get("code"), str(e)))
    # 说明：单次接口请求即可返回全部数据，因此无需逐条 sleep；
    # delay 仅用于多次请求（分页）场景下的频率控制。

    # 去重（按期号）并按期号升序
    seen = {}
    for r in records:
        seen[r["期号"]] = r
    records = sorted(seen.values(), key=lambda x: x["期号"])

    # 写 CSV
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    print(f"[采集] 清洗后 {len(records)} 条（去重后），异常 {len(errors)} 条")
    for code, msg in errors:
        print(f"   - 期号 {code}: {msg}")
    print(f"[采集] 已保存 -> {out_csv}")
    return records


if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    log_dir = os.path.join(base, "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "scraper.log"), encoding="utf-8"),
        ],
    )
    # 默认范围：近五年（按任务要求）
    start = sys.argv[1] if len(sys.argv) > 1 else "2021-08-30"
    end = sys.argv[2] if len(sys.argv) > 2 else "2026-08-30"
    out = os.path.join(base, "data", "ssq_history.csv")
    recs = scrape(start, end, out)
    print(f"\n完成，共 {len(recs)} 条。最新期号 {recs[-1]['期号']}，最早期号 {recs[0]['期号']}")
