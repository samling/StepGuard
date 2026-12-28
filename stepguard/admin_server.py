"""Standalone StepGuard Admin UI, JSON API, SSE, and Prometheus service (:4011)."""

import argparse
import asyncio
import logging
import signal
import time
from contextlib import suppress

import uvicorn

from .admin import create_admin_app
from .config import AppConfig, load_config
from .storage import Storage

logger = logging.getLogger("stepguard")


def build_admin_storage(cfg: AppConfig) -> Storage:
    return Storage(
        cfg.storage.db_path,
        known_capacity=cfg.storage.known_cache_capacity,
        trace_retention_days=cfg.storage.trace_retention_days,
        max_traces=cfg.storage.max_traces,
        cache_unused_days=cfg.storage.cache_unused_days,
        jsonl_mirror_path=cfg.storage.jsonl_mirror_path,
    )


async def run_admin_server(cfg: AppConfig):
    """Run only the admin UI/API service against the shared SQLite WAL database."""
    started_at = time.time()
    storage = build_admin_storage(cfg)
    admin_app = create_admin_app(cfg, storage, started_at=started_at)
    admin_srv = uvicorn.Server(
        uvicorn.Config(
            admin_app,
            host=cfg.admin_host,
            port=cfg.admin_port,
            log_level="warning",
            access_log=False,
        )
    )
    admin_srv.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    loop = asyncio.get_running_loop()

    def _shutdown():
        admin_srv.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, _shutdown)

    logger.info(
        "stepguard admin starting admin=%s:%d db=%s",
        cfg.admin_host,
        cfg.admin_port,
        cfg.storage.db_path or ":memory:",
    )
    try:
        await admin_srv.serve()
    finally:
        storage.close()


def main():
    parser = argparse.ArgumentParser(description="StepGuard standalone Admin UI and metrics service")
    parser.add_argument("--config", "-c", default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    asyncio.run(run_admin_server(cfg))


if __name__ == "__main__":
    main()
