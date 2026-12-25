from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta, timezone

from core.config_loader import Config
from engines.runner import EngineRunner

logger = logging.getLogger("eth_supertrend_bot.hourly_trigger")


def _seconds_until_next_trigger(buffer_minutes: float) -> float:
    now = datetime.now(timezone.utc)
    next_hour = (now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1))
    trigger_time = next_hour + timedelta(minutes=buffer_minutes)
    return max((trigger_time - now).total_seconds(), 1.0)


def run_scheduler_loop(runner: EngineRunner, config: Config, stop_event):
    logger.info("Engine scheduler loop starting (buffer=%.2fmin after each hour UTC)",
                config.trigger.buffer_minutes)
    while not stop_event.is_set():
        wait_seconds = _seconds_until_next_trigger(config.trigger.buffer_minutes)
        logger.debug("Sleeping %.1fs until next Function 1 check", wait_seconds)
        if stop_event.wait(timeout=wait_seconds):
            break
        try:
            for decision in runner.check_for_signals():
                logger.info("[%s@%s] check result: take_trade=%s reason=%s", decision.source,
                            decision.symbol, decision.take_trade, decision.reason)
                yield decision
        except Exception as e:
            logger.exception("Unhandled error in Function 1 scheduler check: %s", e)


def run_file_watch_loop(runner: EngineRunner, config: Config, stop_event):
    logger.info("Engine file-watch loop starting (polling every %ds)",
                config.trigger.file_watch_poll_seconds)
    last_mtime = None
    while not stop_event.is_set():
        try:
            mtime = os.path.getmtime(config.csv_path)
        except OSError:
            mtime = None

        if mtime is not None and mtime != last_mtime:
            last_mtime = mtime
            try:
                for decision in runner.check_for_signals():
                    logger.info("[%s@%s] check result (file-watch): take_trade=%s reason=%s",
                                decision.source, decision.symbol, decision.take_trade,
                                decision.reason)
                    yield decision
            except Exception as e:
                logger.exception("Unhandled error in Function 1 file-watch check: %s", e)

        if stop_event.wait(timeout=config.trigger.file_watch_poll_seconds):
            break
