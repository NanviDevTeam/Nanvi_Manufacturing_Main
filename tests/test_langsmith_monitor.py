from langsmith_monitor import _safe_inputs, _safe_outputs


def test_safe_inputs_keep_only_payload_shapes():
    safe = _safe_inputs(
        {
            "image": b"private drawing bytes",
            "prompt": "private drawing prompt",
            "metadata": {"drawing_number": "private"},
        }
    )

    assert safe == {
        "image": {"type": "bytes", "size_bytes": 21},
        "prompt": {"type": "string", "length": 22},
        "metadata": {"type": "mapping", "item_count": 1},
    }


def test_safe_outputs_keep_only_allowlisted_status_and_counts():
    safe = _safe_outputs(
        {
            "status": "completed",
            "success": True,
            "response": "private model output",
            "items": [{"text": "private extracted text"}],
        }
    )

    assert safe["status"] == "completed"
    assert safe["success"] is True
    assert safe["collection_counts"] == {"items": 1}
    assert "response" not in safe
