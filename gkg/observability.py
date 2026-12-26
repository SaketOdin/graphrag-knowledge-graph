"""Structured logging (structlog) and Prometheus metrics."""

from __future__ import annotations

import logging
from typing import Any

import structlog
from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter("gkg_http_requests_total", "HTTP requests", ["route", "method", "status"])
HTTP_LATENCY = Histogram("gkg_http_request_seconds", "HTTP request latency", ["route"])
QUESTIONS = Counter("gkg_questions_total", "Questions answered", ["mode", "template", "outcome"])
QUESTION_LATENCY = Histogram("gkg_question_seconds", "Question latency", ["mode"],
                             buckets=(0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60))
EXTRACTION_CALLS = Counter("gkg_extraction_calls_total", "Extractor calls (one per chunk)", ["extractor"])
DOCUMENTS = Counter("gkg_documents_total", "Documents received", ["status"])
RERANK_FAILURES = Counter("gkg_rerank_failures_total", "Searches that kept their order: reranker failed")
GRAPH_WRITES = Counter("gkg_graph_writes_total", "Graph writes", ["kind"])
DROPPED_RELATIONS = Counter("gkg_dropped_relations_total", "Extracted relations rejected", ["reason"])
PLAN_REJECTIONS = Counter("gkg_plan_rejections_total", "Query plans rejected by validation", ["reason"])
LLM_TOKENS = Counter("gkg_llm_tokens_total", "LLM tokens (estimated when offline)", ["phase", "kind"])


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    renderer: Any = (structlog.processors.JSONRenderer() if env == "prod"
                     else structlog.dev.ConsoleRenderer(colors=False))
    structlog.configure(processors=[
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        renderer,
    ])


def quiet_logging() -> None:
    """For CLI/eval runs: only warnings and above."""
    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
