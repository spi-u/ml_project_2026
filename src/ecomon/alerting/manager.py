import pandas as pd

from ecomon.alerting.notifiers import format_alert, format_digest
from ecomon.schema import SEVERITIES

# два независимых источника в одной точке за это время поднимают уровень до критичного
ESCALATE_WINDOW = pd.Timedelta("72h")
# info пишется только в журнал, в telegram идет от warning и выше
SEND_FROM = "warning"


def rank(severity):
    return SEVERITIES.index(severity)


def status_changes(alerts, rules, now):
    """эпизод горит, пока новые точки приходят не реже resolve_after его правила."""
    changes = []
    for alert in alerts:
        rule = rules.get(alert["rule_id"])
        if rule is None:
            continue
        status = "firing" if alert["end_ts"] >= now - rule["resolve_after"] else "resolved"
        if status != alert["status"]:
            changes.append((alert["alert_id"], status))
    return changes


def escalate(alert, others, now):
    sources = {
        other["source"]
        for other in others
        if other["site_id"] == alert["site_id"]
        and other["source"] is not None
        and rank(other["severity"]) >= rank(SEND_FROM)
        and other["end_ts"] >= now - ESCALATE_WINDOW
    }
    sources.add(alert["source"])
    if len(sources) < 2 or alert["severity"] == "critical":
        return alert
    note = f"\nПодтверждают источники: {', '.join(sorted(sources))}"
    return {**alert, "severity": "critical", "message": alert["message"] + note}


def decide(alert, rule, last, now):
    if alert["end_ts"] < now - rule["resolve_after"]:
        # эпизод кончился раньше, чем его увидели, например архив спутника
        return "archive"
    if rank(alert["severity"]) < rank(SEND_FROM):
        return "journal"
    if last is not None and now - last < rule["repeat_interval"]:
        return "cooldown"
    return "send"


def plan(pending, active, last_sent, rules, now):
    """судьба каждого нового оповещения: отправить, пауза, архив или только журнал."""
    sent = dict(last_sent)
    decisions = []
    for alert in sorted(pending, key=lambda a: (-rank(a["severity"]), a["end_ts"])):
        rule = rules.get(alert["rule_id"])
        if rule is None:
            continue
        delivery = decide(alert, rule, sent.get(alert["fingerprint"]), now)
        if delivery == "send":
            alert = escalate(alert, active + pending, now)
            sent[alert["fingerprint"]] = now
        decisions.append({**alert, "delivery": delivery})
    return decisions


def compose(decisions, now):
    """критичные уходят по одному, остальные одной сводкой за запуск."""
    ready = [d for d in decisions if d["delivery"] == "send"]
    critical = [d for d in ready if d["severity"] == "critical"]
    rest = [d for d in ready if d["severity"] != "critical"]
    messages = [(format_alert(d), [d], "sent") for d in critical]
    if len(rest) == 1:
        messages.append((format_alert(rest[0]), rest, "sent"))
    elif rest:
        messages.append((format_digest(rest, now), rest, "digest"))
    return messages
