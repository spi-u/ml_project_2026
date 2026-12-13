import argparse
import logging
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta

from ecomon import pipeline
from ecomon.alerting.notifiers import ConsoleNotifier, TelegramNotifier
from ecomon.config import ROOT, ConfigError, load_config, load_rules, resolve, telegram_credentials
from ecomon.connectors.base import ConnectorError
from ecomon.storage import Storage

log = logging.getLogger("ecomon")

DASHBOARD_APP = ROOT / "src" / "ecomon" / "dashboard" / "app.py"


def setup_logging(verbose):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


def make_notifier(channel):
    if channel == "telegram":
        token, chat_id = telegram_credentials()
        return TelegramNotifier(token, chat_id)
    return ConsoleNotifier()


def parse_date(text):
    return date.fromisoformat(text)


def parse_moment(text):
    moment = datetime.fromisoformat(text)
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def cmd_ingest(args, cfg):
    end = args.end or date.today()
    start = args.start or end - timedelta(days=3)
    with Storage(resolve(cfg["db_path"])) as storage:
        n = pipeline.ingest(cfg, storage, start, end, offline=args.offline, save=args.save_sample)
    print(f"загружено наблюдений: {n}")


def cmd_analyze(args, cfg):
    now = args.now or datetime.now(UTC)
    rules = load_rules(cfg)
    with Storage(resolve(cfg["db_path"])) as storage:
        total, new = pipeline.analyze(cfg, rules, storage, now)
    print(f"срабатываний: {total}, новых оповещений: {new}")


def cmd_alerts(args, cfg):
    with Storage(resolve(cfg["db_path"])) as storage:
        if args.send:
            rules = load_rules(cfg)
            notifier = make_notifier(args.channel)
            counts = pipeline.notify(storage, notifier, rules, datetime.now(UTC), args.limit)
            print(
                f"сообщений: {counts['messages']}, в паузе: {counts['cooldown']}, "
                f"в архив: {counts['archive']}"
            )
            return
        df = storage.list_alerts(limit=args.limit)
    if df.empty:
        print("оповещений нет")
        return
    for row in df.itertuples():
        print(f"{row.severity}, {row.start_ts:%d.%m.%Y}\n{row.message}\n")


def cmd_demo(args, cfg):
    rules = load_rules(cfg)
    notifier = make_notifier("telegram" if args.telegram else "console")
    report = pipeline.run_demo(cfg, rules, notifier, offline=not args.online, limit=args.limit)
    lines = [
        f"Демо с {cfg['demo']['start']:%d.%m.%Y} по {cfg['demo']['end']:%d.%m.%Y}",
        f"наблюдений: {report['observations']}",
        f"оповещений: {report['alerts']}",
        f"сообщений в {notifier.name}: {report['messages']} "
        f"(отдельно {report['sent']}, в сводках {report['digest']})",
        f"не отправлено: пауза {report['cooldown']}, архив {report['archive']}, "
        f"только журнал {report['journal']}",
        "веб-панель: make dashboard",
    ]
    print("\n".join(lines))


def cmd_dashboard(args, cfg):
    key = "demo" if args.demo else "main"
    db = resolve(cfg["demo"]["db_path"] if args.demo else cfg["db_path"])
    env = {**os.environ, "ECO_DB_PATH": str(db), "ECO_DB_KIND": key}
    cmd = [sys.executable, "-m", "streamlit", "run", str(DASHBOARD_APP)]
    subprocess.run(cmd, env=env, check=False)


def build_parser():
    parser = argparse.ArgumentParser(prog="eco", description="Экомонитор Камчатки")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="загрузить данные в базу")
    p.add_argument("--start", type=parse_date)
    p.add_argument("--end", type=parse_date)
    p.add_argument("--offline", action="store_true", help="брать данные из data/sample")
    p.add_argument("--save-sample", action="store_true", help="сохранить ответы в data/sample")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("analyze", help="прогнать правила")
    p.add_argument("--now", type=parse_moment, help="момент оценки, по умолчанию сейчас")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("alerts", help="показать или отправить оповещения")
    p.add_argument("--send", action="store_true")
    p.add_argument("--channel", choices=["console", "telegram"], default="console")
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(func=cmd_alerts)

    p = sub.add_parser("demo", help="сквозной прогон на офлайн-срезе")
    p.add_argument("--online", action="store_true", help="скачать данные заново")
    p.add_argument("--telegram", action="store_true", help="отправить в telegram")
    p.add_argument("--limit", type=int, help="не больше стольких сообщений")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("dashboard", help="открыть веб-панель")
    p.add_argument("--demo", action="store_true", help="показать базу демо")
    p.set_defaults(func=cmd_dashboard)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_logging(args.verbose)
    try:
        args.func(args, load_config())
    except (ConfigError, ConnectorError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
