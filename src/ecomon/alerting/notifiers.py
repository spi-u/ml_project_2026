import html
import logging
import re
import sys
import time

import httpx

log = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"
TELEGRAM_MAX_TEXT = 4096
MIN_INTERVAL_S = 1.0

LABELS = {"critical": "Критично", "warning": "Внимание", "info": "Инфо"}


class NotifyError(RuntimeError):
    pass


def alert_block(alert):
    # первая строка текста это заголовок, остальное поля, все экранируем для html telegram
    title, *fields = alert["message"].split("\n")
    head = f"<b>{LABELS[alert['severity']]}. {html.escape(title, quote=False)}</b>"
    return "\n".join([head, *(html.escape(f, quote=False) for f in fields)])


def format_alert(alert):
    return alert_block(alert)[:TELEGRAM_MAX_TEXT]


def format_digest(alerts, now):
    head = f"<b>Сводка за {now:%d.%m.%Y}, оповещений: {len(alerts)}</b>"
    parts = [head]
    for i, alert in enumerate(alerts):
        block = alert_block(alert)
        tail = f"и еще {len(alerts) - i}, полный список в журнале"
        # режем по целым блокам, обрезанный html telegram не примет
        if len("\n\n".join([*parts, block, tail])) > TELEGRAM_MAX_TEXT:
            parts.append(tail)
            break
        parts.append(block)
    return "\n\n".join(parts)


def plain_text(text):
    return html.unescape(re.sub(r"</?b>", "", text))


class ConsoleNotifier:
    name = "console"

    def __init__(self, stream=None):
        self.stream = stream or sys.stdout

    def send_text(self, text):
        self.stream.write(plain_text(text) + "\n\n")


class TelegramNotifier:
    name = "telegram"

    def __init__(self, token, chat_id, client=None, sleep=time.sleep):
        self.chat_id = chat_id
        self.url = f"{TELEGRAM_API}/bot{token}/sendMessage"
        self.client = client or httpx.Client(timeout=15)
        self.sleep = sleep
        self.last_sent = float("-inf")

    def send_text(self, text):
        self.throttle()
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        resp = self.post(payload)
        if resp.status_code == 429:
            retry_after = read_json(resp).get("parameters", {}).get("retry_after", 5)
            log.warning("telegram просит подождать %s с", retry_after)
            self.sleep(float(retry_after))
            resp = self.post(payload)
        if resp.status_code != 200:
            description = read_json(resp).get("description", "")
            raise NotifyError(f"telegram ответил {resp.status_code} {description}".strip())

    def post(self, payload):
        try:
            resp = self.client.post(self.url, json=payload)
        except httpx.HTTPError as exc:
            # текст исключения может содержать url с токеном, поэтому отдаем только тип ошибки
            raise NotifyError(f"telegram недоступен: {type(exc).__name__}") from None
        self.last_sent = time.monotonic()
        return resp

    def throttle(self):
        wait = MIN_INTERVAL_S - (time.monotonic() - self.last_sent)
        if wait > 0:
            self.sleep(wait)


def read_json(resp):
    try:
        data = resp.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
