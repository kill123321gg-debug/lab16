import json
import os
import smtplib
from datetime import datetime
from email.mime.text import MIMEText
from email.header import Header

import requests


def get_stock_price_cn(ticker: str) -> str:
    """
    获取A股股票实时行情（新浪财经接口）
    :param ticker: 6位股票代码，如600519、000001
    :return: 股票信息JSON字符串
    """
    try:
        # 自动判断市场：6开头=沪市(sh)，0/3开头=深市(sz)
        if ticker.startswith("6"):
            code = f"sh{ticker}"
        else:
            code = f"sz{ticker}"

        # 新浪官方免费接口
        url = f"https://hq.sinajs.cn/list={code}"
        headers = {"Referer": "https://finance.sina.com/"}
        res = requests.get(url, headers=headers, timeout=5)
        res.raise_for_status()

        # 解析返回数据
        data = res.text.split('"')[1].split(',')

        # 股票没找到/停牌
        if len(data) < 3:
            return json.dumps({
                "status": "error",
                "message": f"未找到股票：{ticker}"
            }, ensure_ascii=False)

        # 字段说明
        result = {
            "name": data[0],                # 股票名称
            "ticker": ticker,               # 股票代码
            "current_price": float(data[3]),# 当前价
            "open": float(data[1]),         # 开盘价
            "last_close": float(data[2]),   # 昨收价
            "high": float(data[4]),         # 最高
            "low": float(data[5]),          # 最低
            "change_percent": round((float(data[3]) - float(data[2])) / float(data[2]) * 100, 2),
            "status": "success"
        }
        return json.dumps(result, indent=2, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": f"获取失败：{str(e)}"
        }, ensure_ascii=False)


def send_email(to_email: str, subject: str, body: str) -> str:
    """
    发送电子邮件（SMTP协议）
    :param to_email: 收件人邮箱地址
    :param subject: 邮件主题
    :param body: 邮件正文内容
    :return: 邮件发送结果JSON字符串
    """
    try:
        smtp_server = os.environ.get("SMTP_SERVER", "smtp.qq.com")
        smtp_port = int(os.environ.get("SMTP_PORT", "587"))
        smtp_username = os.environ.get("SMTP_USERNAME", "")
        smtp_password = os.environ.get("SMTP_PASSWORD", "")
        from_email = os.environ.get("FROM_EMAIL", "")
        from_name = os.environ.get("FROM_NAME", "AI数字人助手")

        if not smtp_username or not smtp_password or not from_email:
            return json.dumps({
                "status": "error",
                "message": "SMTP配置不完整，请检查环境变量 SMTP_USERNAME, SMTP_PASSWORD, FROM_EMAIL"
            }, ensure_ascii=False)

        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = Header(subject, "utf-8")
        msg["From"] = from_email
        msg["To"] = to_email

        send_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(smtp_username, smtp_password)
            server.sendmail(from_email, [to_email], msg.as_string())

        result = {
            "status": "success",
            "message": "邮件发送成功",
            "to_email": to_email,
            "subject": subject,
            "send_time": send_time
        }
        return json.dumps(result, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": f"邮件发送失败：{str(e)}"
        }, ensure_ascii=False)


def send_dingtalk_message(message: str) -> str:
    """
    发送钉钉群消息（通过钉钉机器人Webhook）
    :param message: 要发送的消息内容
    :return: 发送结果JSON字符串
    """
    try:
        webhook_url = os.environ.get("DINGTALK_WEBHOOK_URL", "")

        if not webhook_url:
            return json.dumps({
                "status": "error",
                "message": "钉钉Webhook未配置，请设置环境变量 DINGTALK_WEBHOOK_URL"
            }, ensure_ascii=False)

        payload = {
            "msgtype": "text",
            "text": {
                "content": message
            }
        }

        headers = {"Content-Type": "application/json"}
        response = requests.post(webhook_url, json=payload, headers=headers, timeout=10)

        if response.ok and response.json().get("errcode") == 0:
            send_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            result = {
                "status": "success",
                "message": "钉钉消息发送成功",
                "content": message,
                "send_time": send_time
            }
            return json.dumps(result, ensure_ascii=False, indent=2)
        else:
            return json.dumps({
                "status": "error",
                "message": f"钉钉消息发送失败：{response.text}"
            }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": f"钉钉消息发送失败：{str(e)}"
        }, ensure_ascii=False)
