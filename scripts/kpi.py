from __future__ import annotations

import argparse

from app.kpi import kpi_summary, record_kpi_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Record and summarize KPI timing runs")
    sub = parser.add_subparsers(dest="command", required=True)

    add_cmd = sub.add_parser("add", help="Record a timing run")
    add_cmd.add_argument("--task-id", required=True, type=str)
    add_cmd.add_argument("--mode", required=True, choices=["manual", "copilot"])
    add_cmd.add_argument("--duration-sec", required=True, type=float)
    add_cmd.add_argument("--notes", default="", type=str)

    summary_cmd = sub.add_parser("summary", help="Show KPI summary")
    summary_cmd.add_argument("--task-id", default=None, type=str)

    args = parser.parse_args()

    if args.command == "add":
        payload = record_kpi_run(
            task_id=args.task_id,
            mode=args.mode,
            duration_sec=args.duration_sec,
            notes=args.notes,
        )
        print(payload)
        return

    if args.command == "summary":
        print(kpi_summary(task_id=args.task_id))


if __name__ == "__main__":
    main()
