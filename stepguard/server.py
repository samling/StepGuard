"""Dual-port asyncio server running StepGuard inference (:4010) and Web UI/Admin (:4011)."""

import argparse
import asyncio
import logging
import signal
import time
from contextlib import suppress

import uvicorn

from . import reranker, step_check, system_one
from .admin import create_admin_app
from .config import AppConfig, load_config
from .proxy import create_proxy_app
from .storage import Storage
from .upstream import UpstreamClient

logger = logging.getLogger("stepguard")


def configure_reranker(cfg: AppConfig):
    rr = cfg.reranker
    reranker.RERANKER_URL = rr.url
    reranker.RERANKER_MODEL = rr.model
    reranker.RERANKER_API_KEY = rr.api_key
    reranker.RERANKER_TIMEOUT_S = rr.timeout_s
    reranker.RERANKER_NORMALIZE = rr.normalize
    reranker.RERANKER_SKILL_TOP_K = rr.skill_top_k
    reranker.RERANKER_SKILL_MIN_SCORE = rr.skill_min_score
    reranker.RERANKER_RULE_MIN_SCORE = rr.rule_min_score


def configure_system_one(cfg: AppConfig):
    s1 = cfg.system_one
    system_one.SYSTEM_ONE_URL = s1.url
    system_one.SYSTEM_ONE_MODEL = s1.model
    system_one.SYSTEM_ONE_API_KEY = s1.api_key
    system_one.SYSTEM_ONE_TIMEOUT_S = s1.timeout_s
    system_one.SYSTEM_ONE_AUDIT_PASS_MAX_PROB = s1.audit_pass_max_prob
    system_one.SYSTEM_ONE_CHOICE_MIN_PROB = s1.choice_min_prob
    system_one.SYSTEM_ONE_GATE_AUDIT = s1.gate_audit
    system_one.SYSTEM_ONE_GATE_ORDERS = s1.gate_orders
    system_one.SYSTEM_ONE_GATE_ANSWERS = s1.gate_answers
    system_one.SYSTEM_ONE_ROUTE_SKILLS = s1.route_skills
    system_one.SYSTEM_ONE_CLASSIFY_TIME = s1.classify_time
    system_one.SYSTEM_ONE_ADAPTIVE_ROUTING = s1.adaptive_routing
    system_one.SYSTEM_ONE_SINGLE_MAX_TOKENS = s1.single_max_tokens
    system_one.SYSTEM_ONE_BATCH_MAX_TOKENS = s1.batch_max_tokens


def build_storage(cfg: AppConfig) -> Storage:
    return Storage(
        cfg.storage.db_path,
        known_capacity=cfg.storage.known_cache_capacity,
        trace_retention_days=cfg.storage.trace_retention_days,
        max_traces=cfg.storage.max_traces,
        cache_unused_days=cfg.storage.cache_unused_days,
        jsonl_mirror_path=cfg.storage.jsonl_mirror_path,
    )


async def run_proxy_server(cfg: AppConfig):
    """Run only the inference proxy service (:4010)."""
    configure_reranker(cfg)
    configure_system_one(cfg)
    storage = build_storage(cfg)
    step_check.bind_storage(storage)
    upstream = UpstreamClient()
    proxy_app = create_proxy_app(cfg, storage, upstream)
    proxy_srv = uvicorn.Server(
        uvicorn.Config(
            proxy_app,
            host=cfg.inference_host,
            port=cfg.inference_port,
            log_level="warning",
            access_log=False,
        )
    )
    proxy_srv.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    loop = asyncio.get_running_loop()

    def _shutdown():
        proxy_srv.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, _shutdown)

    logger.info(
        "stepguard inference starting inference=%s:%d routes=%s db=%s",
        cfg.inference_host,
        cfg.inference_port,
        sorted(cfg.routes.keys()),
        cfg.storage.db_path or ":memory:",
    )
    try:
        await proxy_srv.serve()
    finally:
        await upstream.aclose()
        await reranker.aclose()
        await system_one.aclose()
        storage.close()


async def run_servers(cfg: AppConfig):
    # Legacy single-process mode: inference proxy + admin UI sharing one Storage object.
    started_at = time.time()
    configure_reranker(cfg)
    configure_system_one(cfg)
    storage = build_storage(cfg)
    step_check.bind_storage(storage)
    upstream = UpstreamClient()

    proxy_app = create_proxy_app(cfg, storage, upstream)
    admin_app = create_admin_app(cfg, storage, started_at=started_at)

    proxy_srv = uvicorn.Server(
        uvicorn.Config(
            proxy_app,
            host=cfg.inference_host,
            port=cfg.inference_port,
            log_level="warning",
            access_log=False,
        )
    )
    admin_srv = uvicorn.Server(
        uvicorn.Config(
            admin_app,
            host=cfg.admin_host,
            port=cfg.admin_port,
            log_level="warning",
            access_log=False,
        )
    )

    # Disable uvicorn's own signal handlers so one SIGINT/SIGTERM shuts down both cleanly.
    proxy_srv.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]
    admin_srv.install_signal_handlers = lambda: None  # pyright: ignore[reportAttributeAccessIssue]

    loop = asyncio.get_running_loop()

    def _shutdown():
        proxy_srv.should_exit = True
        admin_srv.should_exit = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, _shutdown)

    logger.info(
        "stepguard starting inference=%s:%d admin=%s:%d routes=%s db=%s",
        cfg.inference_host,
        cfg.inference_port,
        cfg.admin_host,
        cfg.admin_port,
        sorted(cfg.routes.keys()),
        cfg.storage.db_path or ":memory:",
    )
    try:
        await asyncio.gather(proxy_srv.serve(), admin_srv.serve())
    finally:
        await upstream.aclose()
        await reranker.aclose()
        await system_one.aclose()
        storage.close()


def main():
    parser = argparse.ArgumentParser(description="StepGuard standalone instruction-adherence proxy service")
    parser.add_argument("--config", "-c", default=None, help="Path to config.yaml")
    parser.add_argument(
        "--with-admin",
        action="store_true",
        help="Also run the admin UI in this process (legacy single-process mode)",
    )
    parser.add_argument(
        "--admin-only",
        "--admin",
        dest="admin_only",
        action="store_true",
        help="Run only the admin UI service in this process",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.admin_only:
        from .admin_server import run_admin_server

        asyncio.run(run_admin_server(cfg))
    elif args.with_admin:
        asyncio.run(run_servers(cfg))
    else:
        asyncio.run(run_proxy_server(cfg))


if __name__ == "__main__":
    main()
