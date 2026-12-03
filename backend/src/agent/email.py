import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

auth_code = os.getenv("AUTH_CODE", "")
sender = "2541884980@qq.com"
receiver = sender
trigger_subject = "TRIGGER_SHORTCUT" # 快捷指令靠这个关键词识别

msg = EmailMessage()
msg["From"] = sender
msg["To"] = receiver
msg["Subject"] = trigger_subject

def send_email(keyword, link):
    msg.set_content(
        f"触发快捷指令的消息\n关键词： {keyword}\nlink: {link}"
    )
    with smtplib.SMTP_SSL("smtp.qq.com", 465) as smtp:
        smtp.login(sender, auth_code)
        smtp.send_message(msg)
        print("邮件发送成功，等待iPhone快捷指令触发")