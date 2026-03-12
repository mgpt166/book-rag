"""
Unit tests for observability.py

No external dependencies — LangSmith calls are mocked throughout.

Test coverage:
  - PipelineMetrics defaults and total_tokens property
  - PipelineMetrics.to_dict() structure and keys
  - PipelineTracer.start/stop records elapsed time > 0
  - PipelineTracer.stop without matching start logs warning and returns 0
  - PipelineTracer.record_tokens accumulates across multiple calls
  - PipelineTracer.record_retrieval stores all three stats
  - PipelineTracer.get_metrics returns PipelineMetrics with total_latency_ms set
  - PipelineTracer.log_metrics emits a log record containing 'PIPELINE METRICS'
  - LangSmith: root run created on init when tracing enabled
  - LangSmith: child span opened on start(), closed on stop()
  - LangSmith: root span closed with outputs on log_metrics()
  - LangSmith: no spans created when tracing disabled
  - LangSmith: RunTree failures never raise (graceful fallback)
"""

import logging
import time
from unittest.mock import MagicMock, patch

import pytest

from src.app.rag_pipeline.observability import PipelineMetrics, PipelineTracer


# ── PipelineMetrics ────────────────────────────────────────────────────────────

class TestPipelineMetrics:

    def test_default_query_is_empty(self):
        assert PipelineMetrics().query == ""

    def test_default_token_counts_are_zero(self):
        m = PipelineMetrics()
        assert m.input_tokens == 0
        assert m.output_tokens == 0

    def test_total_tokens_is_sum(self):
        m = PipelineMetrics(input_tokens=100, output_tokens=50)
        assert m.total_tokens == 150

    def test_to_dict_contains_required_keys(self):
        """to_dict() must return a dict with tokens, stage_latencies_ms, retrieval keys."""
        d = PipelineMetrics().to_dict()
        assert "tokens" in d
        assert "stage_latencies_ms" in d
        assert "retrieval" in d
        assert "total_latency_ms" in d

    def test_to_dict_tokens_structure(self):
        m = PipelineMetrics(input_tokens=10, output_tokens=5)
        d = m.to_dict()
        assert d["tokens"]["input"] == 10
        assert d["tokens"]["output"] == 5
        assert d["tokens"]["total"] == 15

    def test_to_dict_retrieval_structure(self):
        m = PipelineMetrics(chunks_retrieved=10, chunks_after_rerank=5, context_chars=1200)
        d = m.to_dict()
        assert d["retrieval"]["chunks_retrieved"] == 10
        assert d["retrieval"]["chunks_after_rerank"] == 5
        assert d["retrieval"]["context_chars"] == 1200

    def test_to_dict_long_query_truncated_to_80_chars(self):
        """Queries longer than 80 chars must be truncated in to_dict()."""
        long_query = "q" * 200
        d = PipelineMetrics(query=long_query).to_dict()
        assert len(d["query_preview"]) <= 83  # 80 + "..."


# ── PipelineTracer.start / stop ────────────────────────────────────────────────

class TestStartStop:

    def test_stop_after_start_returns_positive_elapsed(self):
        """Stopping a started timer must return elapsed time > 0."""
        tracer = PipelineTracer()
        tracer.start("retrieve")
        time.sleep(0.01)
        elapsed = tracer.stop("retrieve")
        assert elapsed > 0

    def test_stop_records_elapsed_in_metrics(self):
        """Elapsed time must be stored in stage_latencies_ms."""
        tracer = PipelineTracer()
        tracer.start("rerank")
        time.sleep(0.01)
        tracer.stop("rerank")
        assert "rerank" in tracer.get_metrics().stage_latencies_ms
        assert tracer.get_metrics().stage_latencies_ms["rerank"] > 0

    def test_stop_without_start_returns_zero(self):
        """Calling stop() without a matching start() must return 0."""
        tracer = PipelineTracer()
        elapsed = tracer.stop("nonexistent")
        assert elapsed == 0.0

    def test_stop_without_start_logs_warning(self, caplog):
        """Calling stop() without matching start() must emit a warning log."""
        tracer = PipelineTracer()
        with caplog.at_level(logging.WARNING, logger="src.app.rag_pipeline.observability"):
            tracer.stop("ghost_stage")
        assert any("ghost_stage" in r.message for r in caplog.records)

    def test_multiple_stages_tracked_independently(self):
        """Different stage names must be stored as separate entries."""
        tracer = PipelineTracer()
        tracer.start("stage_a")
        tracer.start("stage_b")
        time.sleep(0.005)
        tracer.stop("stage_a")
        tracer.stop("stage_b")
        latencies = tracer.get_metrics().stage_latencies_ms
        assert "stage_a" in latencies
        assert "stage_b" in latencies


# ── PipelineTracer.record_tokens ───────────────────────────────────────────────

class TestRecordTokens:

    def test_tokens_accumulated_across_calls(self):
        """Multiple record_tokens() calls must accumulate totals."""
        tracer = PipelineTracer()
        tracer.record_tokens(input_tokens=100, output_tokens=50)
        tracer.record_tokens(input_tokens=30, output_tokens=10)
        m = tracer.get_metrics()
        assert m.input_tokens == 130
        assert m.output_tokens == 60

    def test_single_record_stored_correctly(self):
        tracer = PipelineTracer()
        tracer.record_tokens(input_tokens=42, output_tokens=17)
        m = tracer.get_metrics()
        assert m.input_tokens == 42
        assert m.output_tokens == 17


# ── PipelineTracer.record_retrieval ───────────────────────────────────────────

class TestRecordRetrieval:

    def test_all_stats_stored(self):
        """record_retrieval() must store all three stats on the metrics object."""
        tracer = PipelineTracer()
        tracer.record_retrieval(chunks_retrieved=10, chunks_after_rerank=5, context_chars=2400)
        m = tracer.get_metrics()
        assert m.chunks_retrieved == 10
        assert m.chunks_after_rerank == 5
        assert m.context_chars == 2400


# ── PipelineTracer.get_metrics ────────────────────────────────────────────────

class TestGetMetrics:

    def test_returns_pipeline_metrics_instance(self):
        assert isinstance(PipelineTracer().get_metrics(), PipelineMetrics)

    def test_total_latency_ms_is_set(self):
        """get_metrics() must finalise total_latency_ms > 0."""
        tracer = PipelineTracer()
        time.sleep(0.01)
        m = tracer.get_metrics()
        assert m.total_latency_ms > 0

    def test_query_stored_on_metrics(self):
        tracer = PipelineTracer(query="my test query")
        assert tracer.get_metrics().query == "my test query"


# ── PipelineTracer.log_metrics ────────────────────────────────────────────────

class TestLogMetrics:

    def test_log_metrics_emits_pipeline_metrics_log(self, caplog):
        """log_metrics() must emit a log record containing 'PIPELINE METRICS'."""
        tracer = PipelineTracer(query="test")
        tracer.record_tokens(input_tokens=5, output_tokens=5)
        with caplog.at_level(logging.INFO, logger="src.app.rag_pipeline.observability"):
            tracer.log_metrics()
        assert any("PIPELINE METRICS" in r.message for r in caplog.records)

    def test_log_metrics_output_is_valid_context(self, caplog):
        """The log message after 'PIPELINE METRICS:' must contain 'tokens'."""
        tracer = PipelineTracer()
        tracer.record_tokens(10, 5)
        with caplog.at_level(logging.INFO, logger="src.app.rag_pipeline.observability"):
            tracer.log_metrics()
        metrics_logs = [r.message for r in caplog.records if "PIPELINE METRICS" in r.message]
        assert len(metrics_logs) == 1
        assert "tokens" in metrics_logs[0]


# ── LangSmith integration ──────────────────────────────────────────────────────

class TestLangSmithTracingEnabled:
    """Verify LangSmith RunTree calls when LANGCHAIN_TRACING_V2=true."""

    def _make_mock_run(self):
        run = MagicMock()
        run.create_child.return_value = MagicMock()
        return run

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", True)
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_root_run_created_on_init(self, mock_make_root):
        mock_make_root.return_value = self._make_mock_run()
        PipelineTracer(query="test query")
        mock_make_root.assert_called_once_with("test query")

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", True)
    @patch("src.app.rag_pipeline.observability._make_child_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_child_run_created_on_start(self, mock_root, mock_child):
        mock_root.return_value = self._make_mock_run()
        mock_child.return_value = MagicMock()
        tracer = PipelineTracer()
        tracer.start("retrieve")
        mock_child.assert_called_once()
        args = mock_child.call_args[0]
        assert args[1] == "retrieve"

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", True)
    @patch("src.app.rag_pipeline.observability._end_child_run")
    @patch("src.app.rag_pipeline.observability._make_child_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_child_run_closed_on_stop(self, mock_root, mock_child, mock_end_child):
        mock_root.return_value = self._make_mock_run()
        child_mock = MagicMock()
        mock_child.return_value = child_mock
        tracer = PipelineTracer()
        tracer.start("rerank")
        tracer.stop("rerank")
        mock_end_child.assert_called_once()
        call_args, call_kwargs = mock_end_child.call_args
        assert call_args[0] is child_mock
        assert "latency_ms" in call_kwargs["outputs"]

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", True)
    @patch("src.app.rag_pipeline.observability._end_root_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_root_run_closed_on_log_metrics(self, mock_root, mock_end_root):
        root_mock = self._make_mock_run()
        mock_root.return_value = root_mock
        tracer = PipelineTracer()
        tracer.log_metrics()
        mock_end_root.assert_called_once()
        call_args, call_kwargs = mock_end_root.call_args
        assert call_args[0] is root_mock
        assert "tokens" in call_kwargs["outputs"]

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", True)
    @patch("src.app.rag_pipeline.observability._end_root_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_log_metrics_passes_error_string_to_root_run(self, mock_root, mock_end_root):
        mock_root.return_value = self._make_mock_run()
        tracer = PipelineTracer()
        tracer.log_metrics(error="something failed")
        _, kwargs = mock_end_root.call_args
        assert kwargs.get("error") == "something failed"


class TestLangSmithTracingDisabled:
    """When tracing is off, no LangSmith functions should be called."""

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", False)
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_no_root_run_when_disabled(self, mock_make_root):
        PipelineTracer(query="test")
        mock_make_root.assert_not_called()

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", False)
    @patch("src.app.rag_pipeline.observability._make_child_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_no_child_run_on_start_when_disabled(self, mock_root, mock_child):
        tracer = PipelineTracer()
        tracer.start("retrieve")
        mock_child.assert_not_called()

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", False)
    @patch("src.app.rag_pipeline.observability._end_root_run")
    @patch("src.app.rag_pipeline.observability._make_root_run")
    def test_no_root_end_on_log_metrics_when_disabled(self, mock_root, mock_end_root):
        tracer = PipelineTracer()
        tracer.log_metrics()
        mock_end_root.assert_not_called()

    @patch("src.app.rag_pipeline.observability._TRACING_ENABLED", False)
    def test_pipeline_still_works_without_tracing(self):
        """Full tracer workflow must complete without errors when tracing is off."""
        tracer = PipelineTracer(query="What is RAG?")
        tracer.start("retrieve")
        tracer.stop("retrieve")
        tracer.record_tokens(input_tokens=100, output_tokens=50)
        tracer.record_retrieval(chunks_retrieved=5, chunks_after_rerank=3, context_chars=800)
        tracer.log_metrics()
        m = tracer.get_metrics()
        assert m.total_tokens == 150
        assert m.chunks_retrieved == 5


class TestLangSmithGracefulFallback:
    """
    LangSmith failures inside the helper functions must never reach the caller.
    Each helper (_make_root_run, _make_child_run, _end_child_run, _end_root_run)
    has its own try/except so the pipeline never hard-fails on tracing errors.
    We test the helpers directly here to keep the tests focused.
    """

    def test_make_root_run_returns_none_on_import_error(self):
        """If langsmith is unavailable, _make_root_run must return None silently."""
        import src.app.rag_pipeline.observability as obs
        with patch.dict("sys.modules", {"langsmith.run_trees": None}):
            result = obs._make_root_run("test query")
        assert result is None

    def test_make_root_run_returns_none_on_runtime_error(self):
        """If RunTree() raises, _make_root_run must return None."""
        import src.app.rag_pipeline.observability as obs
        mock_module = MagicMock()
        mock_module.RunTree.side_effect = Exception("network error")
        with patch.dict("sys.modules", {"langsmith.run_trees": mock_module}):
            result = obs._make_root_run("test query")
        assert result is None

    def test_make_child_run_returns_none_when_parent_is_none(self):
        """_make_child_run with no parent must return None without making any calls."""
        import src.app.rag_pipeline.observability as obs
        result = obs._make_child_run(None, "retrieve", {})
        assert result is None

    def test_make_child_run_returns_none_on_error(self):
        """If create_child() raises, _make_child_run must return None."""
        import src.app.rag_pipeline.observability as obs
        parent = MagicMock()
        parent.create_child.side_effect = Exception("timeout")
        result = obs._make_child_run(parent, "retrieve", {})
        assert result is None

    def test_end_child_run_does_not_raise_when_child_is_none(self):
        """_end_child_run(None, ...) must be a no-op."""
        import src.app.rag_pipeline.observability as obs
        obs._end_child_run(None, {"latency_ms": 10})  # must not raise

    def test_end_child_run_does_not_raise_on_error(self):
        """If child.end() raises, _end_child_run must swallow the exception."""
        import src.app.rag_pipeline.observability as obs
        child = MagicMock()
        child.end.side_effect = Exception("patch failed")
        obs._end_child_run(child, {"latency_ms": 10})  # must not raise

    def test_end_root_run_does_not_raise_when_root_is_none(self):
        """_end_root_run(None, ...) must be a no-op."""
        import src.app.rag_pipeline.observability as obs
        obs._end_root_run(None, {})  # must not raise

    def test_end_root_run_does_not_raise_on_error(self):
        """If root.end() raises, _end_root_run must swallow the exception."""
        import src.app.rag_pipeline.observability as obs
        root = MagicMock()
        root.end.side_effect = Exception("send failed")
        obs._end_root_run(root, {"tokens": {}})  # must not raise
