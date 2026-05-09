import os

import pytest

from pico.metrics import derive_model_roi_metrics, validate_model_roi_metrics_schema
from pico.models import OpenAICompatibleModelClient


pytestmark = pytest.mark.skipif(
    os.environ.get("PICO_RUN_REAL_PROVIDER_TESTS") != "1" or not os.environ.get("OPENAI_API_KEY"),
    reason="set PICO_RUN_REAL_PROVIDER_TESTS=1 and OPENAI_API_KEY to run real provider tests",
)


def test_openai_compatible_real_provider_smoke():
    client = OpenAICompatibleModelClient(
        model=os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),
        base_url=os.environ.get("OPENAI_API_BASE", "https://www.right.codes/codex/v1"),
        api_key=os.environ["OPENAI_API_KEY"],
        temperature=0,
        timeout=120,
    )

    text = client.complete("Return exactly: <final>OK</final>", max_new_tokens=32)
    metadata = dict(client.last_completion_metadata or {})

    assert text.strip()
    assert isinstance(metadata, dict)
    if metadata:
        metrics = derive_model_roi_metrics(
            [
                {
                    "model": os.environ.get("OPENAI_MODEL", "gpt-5.4-mini"),
                    "duration_ms": 0,
                    "input_tokens": metadata.get("input_tokens", 0) or 0,
                    "output_tokens": metadata.get("output_tokens", 0) or 0,
                    "total_tokens": metadata.get("total_tokens", 0) or 0,
                    "cached_tokens": metadata.get("cached_tokens", 0) or 0,
                    "cache_hit": bool(metadata.get("cache_hit")),
                }
            ]
        )
        validate_model_roi_metrics_schema(metrics)
