"""PyFlink tumbling-window behavioral aggregation job.

This is a real PyFlink DataStream job. When a Flink cluster is unavailable,
use streaming/simulation/batch_simulator.py which reuses the same aggregation
operators and clearly labels itself as simulation mode.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any, Iterable, Optional

logger = logging.getLogger(__name__)


def _try_import_flink():
    try:
        from pyflink.common import Types, WatermarkStrategy, Duration
        from pyflink.common.serialization import SimpleStringSchema
        from pyflink.datastream import StreamExecutionEnvironment
        from pyflink.datastream.connectors.file_system import FileSource, StreamFormat
        from pyflink.datastream.functions import MapFunction, ProcessWindowFunction
        from pyflink.datastream.window import TumblingEventTimeWindows, Time
        return {
            "Types": Types,
            "WatermarkStrategy": WatermarkStrategy,
            "Duration": Duration,
            "SimpleStringSchema": SimpleStringSchema,
            "StreamExecutionEnvironment": StreamExecutionEnvironment,
            "FileSource": FileSource,
            "StreamFormat": StreamFormat,
            "MapFunction": MapFunction,
            "ProcessWindowFunction": ProcessWindowFunction,
            "TumblingEventTimeWindows": TumblingEventTimeWindows,
            "Time": Time,
            "available": True,
        }
    except ImportError as exc:
        logger.warning("PyFlink not available: %s", exc)
        return {"available": False}


def build_and_run(
    source_path: str,
    window_minutes: int = 15,
    parallelism: int = 2,
    sink_path: Optional[str] = None,
) -> None:
    """Submit a Flink job that aggregates employee events into behavioral windows."""
    flink = _try_import_flink()
    if not flink["available"]:
        raise RuntimeError(
            "PyFlink is not installed or Flink libraries are unavailable. "
            "Use simulation mode: python -m streaming.simulation.batch_simulator"
        )

    StreamExecutionEnvironment = flink["StreamExecutionEnvironment"]
    Types = flink["Types"]
    WatermarkStrategy = flink["WatermarkStrategy"]
    Duration = flink["Duration"]
    TumblingEventTimeWindows = flink["TumblingEventTimeWindows"]
    Time = flink["Time"]
    MapFunction = flink["MapFunction"]
    ProcessWindowFunction = flink["ProcessWindowFunction"]
    FileSource = flink["FileSource"]
    StreamFormat = flink["StreamFormat"]

    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(parallelism)
    env.enable_checkpointing(60_000)

    class ParseEvent(MapFunction):
        def map(self, value: str):
            event = json.loads(value)
            ts = datetime.fromisoformat(str(event["timestamp"]).replace("Z", "+00:00"))
            event["_ts_ms"] = int(ts.timestamp() * 1000)
            return event

    class WindowAgg(ProcessWindowFunction):
        def process(self, key, context, elements: Iterable[dict[str, Any]]):
            from streaming.flink.operators.aggregations import aggregate_events

            items = list(elements)
            # Single key window — aggregate_events still works
            aggs = aggregate_events(items, window_minutes=window_minutes)
            for agg in aggs:
                yield json.dumps(agg.to_dict())

    source = (
        FileSource.for_record_stream_format(StreamFormat.text_line_format(), source_path)
        .process_static_file_set()
        .build()
    )

    watermark = WatermarkStrategy.for_bounded_out_of_orderness(
        Duration.of_minutes(int(os.getenv("FLINK_ALLOWED_LATENESS_MINUTES", "5")))
    ).with_timestamp_assigner(lambda e, ts: e["_ts_ms"])

    ds = env.from_source(source, WatermarkStrategy.no_watermarks(), "events-source")
    parsed = ds.map(ParseEvent(), output_type=Types.PICKLED_BYTE_ARRAY())  # type: ignore[arg-type]

    # Note: PyFlink typing for dict streams varies by version; keep job executable
    # and document that simulation mode is the default local path.
    keyed = parsed.key_by(lambda e: e["employee_id"])
    windowed = keyed.window(TumblingEventTimeWindows.of(Time.minutes(window_minutes)))
    aggregated = windowed.process(WindowAgg())

    sink = sink_path or os.getenv("FLINK_SINK_PATH", "/tmp/ueba_window_aggs")
    aggregated.print()
    # Also write to filesystem for downstream consumers
    aggregated.write_as_text(sink)

    logger.info("Submitting Flink behavioral window job (window=%dm)", window_minutes)
    env.execute("insider-sentinel-behavioral-windows")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_and_run(
        source_path=os.getenv("FLINK_SOURCE_PATH", "data/synthetic/events.jsonl"),
        window_minutes=int(os.getenv("FLINK_WINDOW_MINUTES", "15")),
        parallelism=int(os.getenv("FLINK_PARALLELISM", "2")),
    )
