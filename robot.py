"""Send one exam record and surface only safe, actionable receipt details."""
import requests


class DeliveryError(Exception):
    """Suitable for display. Do not include the webhook or raw server response."""


def _reason(message):
    text = str(message).lower()
    if "keyword" in text or "关键字" in text or "关键词" in text:
        return "消息未匹配机器人关键词，请核对 DINGTALK_KEYWORD"
    if "sign not match" in text or "签名" in text:
        return "机器人签名校验失败"
    if "ip not" in text or "ip白名单" in text or "ip 不在" in text:
        return "服务器出口 IP 未获允许"
    if "too long" in text or "too large" in text or "过长" in text:
        return "消息过长，请先下载完整记录"
    if "access_token" in text or "invalid token" in text:
        return "机器人访问凭据异常，请核对 Webhook 配置"
    if "too frequent" in text or "limit exceeded" in text or "频繁" in text:
        return "发送频率受限，请稍后重试"
    return "请联系管理员核对机器人配置和发送限制"


def send_record(url, name, record, keyword=""):
    # Add the original title at delivery time so even a saved V2.1 retry has it.
    title = f"# 新的算法提交（{name}）"
    content = record if record.lstrip().startswith(title) else f"{title}\n\n{record}"
    keyword = keyword.strip()
    if keyword and keyword not in content:
        content = f"{keyword}\n{content}"
    payload = {"msgtype": "text", "text": {"content": content}}
    try:
        response = requests.post(url, json=payload, timeout=(5, 15))
    except requests.Timeout:
        raise DeliveryError("请求超时，送达状态未知") from None
    except requests.RequestException:
        raise DeliveryError("网络请求失败，送达状态未知") from None

    status = response.status_code
    try:
        receipt = response.json()
    except ValueError:
        raise DeliveryError(f"HTTP {status}，回执不是有效的 JSON，送达状态未知") from None
    if not isinstance(receipt, dict):
        raise DeliveryError(f"HTTP {status}，回执格式异常，送达状态未知")
    code = receipt.get("errcode", receipt.get("code"))
    if type(code) in (str, int) and str(code) == "0" and 200 <= status < 300:
        return receipt
    if code is None:
        raise DeliveryError(f"HTTP {status}，回执缺少状态码，送达状态未知")
    number = str(code)
    if not (number.removeprefix("-").isdecimal() and len(number) <= 12):
        number = "未知"
    reason = _reason(receipt.get("errmsg") or receipt.get("msg", ""))
    raise DeliveryError(f"HTTP {status}，机器人错误码 {number}，{reason}")
