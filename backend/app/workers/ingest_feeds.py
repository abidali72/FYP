"""Run the persistent feed worker against the configured deployment database."""

import argparse
import signal
from threading import Event
from types import FrameType
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from app.core.dependencies import get_settings
from app.core.logging import configure_logging, get_logger
from app.db.session import dispose_engine, session_scope
from app.services.ingestion import ingest_next_source, register_pakistani_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Process one due source and exit.")
    parser.add_argument(
        "--poll-all",
        action="store_true",
        help="Drain all currently due sources in sequence and exit.",
    )
    parser.add_argument(
        "--seed-pakistan",
        type=UUID,
        default=None,
        metavar="WORKSPACE_ID",
        help="Register all curated Pakistani news channel feeds for WORKSPACE_ID before polling.",
    )
    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format, settings.app_name, settings.app_env)
    logger = get_logger(__name__)
    stopping = Event()

    def stop(_: int, __: FrameType | None) -> None:
        stopping.set()

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        if args.seed_pakistan is not None:
            with session_scope(settings) as db:
                added = register_pakistani_sources(db, args.seed_pakistan)
            logger.info(
                "Registered Pakistani news channel feeds.",
                extra={"workspace_id": str(args.seed_pakistan), "added": len(added)},
            )
            if not args.once and not args.poll_all:
                return

        while not stopping.is_set():
            try:
                processed = ingest_next_source(settings)
            except SQLAlchemyError as exc:
                logger.error(
                    "Feed worker database operation failed.",
                    extra={"error_type": type(exc).__name__},
                )
                if args.once or args.poll_all:
                    raise SystemExit(1) from None
                stopping.wait(5)
                continue
            if args.once:
                return
            if args.poll_all:
                if not processed:
                    return
                continue
            if not processed:
                stopping.wait(2)
    finally:
        dispose_engine()


if __name__ == "__main__":
    main()
