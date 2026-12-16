"""Shared client lifecycle: failed requests are closed, never replayed."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from g2_policy_protocol import protocol
from g2_policy_protocol.runtime import codec
from g2_policy_protocol.runtime.client import PolicyClient
from g2_policy_protocol.runtime.images import decode_images, encode_jpeg


def connected_client(**metadata_options):
    client = PolicyClient()
    client._metadata = protocol.build_metadata(policy_hz=30, required_cameras=[], **metadata_options)
    client._ws = Mock()
    return client, client._ws


def test_invalid_handshake_fails_without_retry_and_snapshot_is_not_accepted():
    client = PolicyClient()
    websocket = Mock()
    metadata = protocol.build_metadata(policy_hz=30, required_cameras=[])
    websocket.recv.return_value = codec.dumps({**metadata, "protocol": "other"})
    with patch("g2_policy_protocol.runtime.client.connect", return_value=websocket) as connect:
        with pytest.raises(ValueError, match="expects"):
            client.connect()
        connect.assert_called_once()
    websocket.close_socket.assert_called_once()
    assert client._ws is None
    with pytest.raises(ConnectionError, match="connect before"):
        _ = client.metadata


def test_metadata_snapshot_cannot_change_negotiated_requirements():
    client, _ = connected_client()
    snapshot = client.metadata
    snapshot["action_spec"]["dim"] = 1
    snapshot["observation_spec"]["pose"] = False
    assert client.metadata["action_spec"]["dim"] == 20
    assert client.metadata["observation_spec"]["pose"] is True


@pytest.mark.parametrize("failure", ["timeout", "send", "decode", "id", "model", "shape"])
def test_failed_exchange_is_aborted_without_reconnect_or_replay(failure):
    client, websocket = connected_client()
    response = protocol.build_response(request_id=1, actions=np.zeros((1, 20)), metadata=client.metadata)
    expected = ValueError
    if failure == "timeout":
        websocket.recv.side_effect = TimeoutError("slow")
        expected = TimeoutError
    elif failure == "send":
        websocket.send.side_effect = OSError("disconnected")
        expected = OSError
    elif failure == "decode":
        websocket.recv.return_value = b"\xc1"
    else:
        if failure == "id":
            response["request_id"] = 99
        elif failure == "model":
            response = protocol.build_error(request_id=1, message="model failed")
            expected = RuntimeError
        else:
            response["actions"] = np.zeros((1, 10), np.float32)
        websocket.recv.return_value = codec.dumps(response)
    with patch("g2_policy_protocol.runtime.client.connect") as connect:
        with pytest.raises(expected):
            client.infer(prompt="test", state=np.zeros(20), images={})
        connect.assert_not_called()
    websocket.send.assert_called_once()
    websocket.close_socket.assert_called_once()
    assert client._ws is None


def test_reset_and_inference_share_a_monotonic_request_sequence():
    client, websocket = connected_client(reset_supported=True)
    websocket.recv.side_effect = [
        codec.dumps(protocol.build_response(request_id=1, actions=np.zeros((1, 20)), metadata=client.metadata)),
        codec.dumps(protocol.build_reset_ack(request_id=2)),
    ]
    client.infer(prompt="test", state=np.zeros(20), images={})
    client.reset()
    messages = [codec.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert [(message["type"], message["request_id"]) for message in messages] == [("obs", 1), ("reset", 2)]


@pytest.mark.parametrize("image_encoding", ["raw", "jpeg"])
def test_client_prepares_current_rgb_frames(image_encoding):
    client, websocket = connected_client(image_encoding=image_encoding)
    client._metadata["required_cameras"] = ["head_color"]
    client._metadata["image_sizes"] = {"head_color": [8, 12]}
    websocket.recv.return_value = codec.dumps(
        protocol.build_response(
            request_id=1,
            actions=np.zeros((1, 20)),
            metadata=client.metadata,
        )
    )
    image = np.full((24, 36, 3), [255, 0, 0], np.uint8)
    client.infer(prompt="test", state=np.zeros(20), images={"head_color": image})
    request = codec.loads(websocket.send.call_args.args[0])
    rgb = decode_images(request["images"], client.metadata)["head_color"]
    assert rgb.shape == (8, 12, 3) and rgb.dtype == np.uint8
    assert rgb[..., 0].min() > 240 and rgb[..., 2].max() < 10


@pytest.mark.parametrize("image_encoding", ["raw", "jpeg"])
def test_history_uses_cached_wire_frames_and_skips_current_preparation(image_encoding):
    client, websocket = connected_client(
        image_encoding=image_encoding,
        observation_spec=dict(
            pose=False, joint=False, prompt=False, history_steps=2, history_hz=10, context_keys=["image_history"]
        ),
    )
    client._metadata["required_cameras"] = ["head_color"]
    client._prepare_images = Mock(side_effect=AssertionError("current image duplicated"))
    frame = np.zeros((8, 12, 3), np.uint8)
    frames = [encode_jpeg(frame)] * 2 if image_encoding == "jpeg" else np.stack([frame, frame])
    websocket.recv.return_value = codec.dumps(
        protocol.build_response(
            request_id=1,
            actions=np.zeros((1, 20)),
            metadata=client.metadata,
        )
    )
    client.infer(images={"head_color": frame}, context={"image_history": {"head_color": frames}}, observation_time_ns=1)
    request = codec.loads(websocket.send.call_args.args[0])
    assert "images" not in request and client.last_stats.prepare_image_s == 0
    np.testing.assert_array_equal(request["context"]["image_history"]["head_color"], frames)
    client._prepare_images.assert_not_called()


def test_cancel_interrupts_blocking_receive_and_prevents_future_reconnects():
    client, websocket = connected_client()
    receiving, closed = Event(), Event()

    def receive(**kwargs):
        receiving.set()
        assert closed.wait(2)
        raise OSError("socket closed")

    websocket.recv.side_effect = receive
    websocket.close_socket.side_effect = closed.set
    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(client.infer, prompt="test", state=np.zeros(20), images={})
        try:
            assert receiving.wait(2)
        finally:
            client.cancel_pending()
        with pytest.raises(ConnectionError, match="cancelled"):
            result.result(timeout=2)
    with patch("g2_policy_protocol.runtime.client.connect") as connect:
        with pytest.raises(ConnectionError, match="cancelled"):
            client.infer(prompt="test", state=np.zeros(20), images={})
        connect.assert_not_called()
    websocket.send.assert_called_once()


def test_cancel_while_connect_is_opening_discards_the_new_socket():
    client = PolicyClient()
    websocket = Mock()

    def opening(*args, **kwargs):
        client.cancel_pending()
        return websocket

    with patch("g2_policy_protocol.runtime.client.connect", side_effect=opening):
        with pytest.raises(ConnectionError, match="cancelled"):
            client.connect()
    websocket.close_socket.assert_called_once()
    websocket.recv.assert_not_called()


def test_infer_timeout_budget_covers_prepare_and_send():
    client, websocket = connected_client()
    client._metadata["required_cameras"] = ["head_color"]
    client._metadata["image_sizes"] = {"head_color": [8, 12]}

    now = [100.0]
    observed_recv_timeouts = []
    original_prepare = client._prepare_images

    def slow_prepare(images, metadata):
        now[0] += 0.35
        return original_prepare(images, metadata)

    def slow_send(payload):
        now[0] += 0.25

    def fake_recv(*, timeout=None):
        observed_recv_timeouts.append(timeout)
        return codec.dumps(protocol.build_response(request_id=1, actions=np.zeros((1, 20)), metadata=client.metadata))

    client._prepare_images = slow_prepare
    websocket.send.side_effect = slow_send
    websocket.recv.side_effect = fake_recv
    with patch("g2_policy_protocol.runtime.client.time.monotonic", side_effect=lambda: now[0]):
        client.infer(
            prompt="test",
            state=np.zeros(20),
            images={"head_color": np.zeros((8, 12, 3), np.uint8)},
            recv_timeout_s=1.0,
        )
    assert len(observed_recv_timeouts) == 1
    assert observed_recv_timeouts[0] == pytest.approx(0.4, abs=1e-6)


def test_infer_aborts_before_send_when_prepare_exhausts_timeout():
    client, websocket = connected_client()
    now = [10.0]

    def slow_prepare(images, metadata):
        now[0] += 0.6
        return {}

    client._prepare_images = slow_prepare
    with patch("g2_policy_protocol.runtime.client.time.monotonic", side_effect=lambda: now[0]):
        with pytest.raises(TimeoutError, match="timed out"):
            client.infer(prompt="test", state=np.zeros(20), images={}, recv_timeout_s=0.5)
    websocket.send.assert_not_called()
    websocket.close_socket.assert_called_once()


def test_connect_with_stop_event_allows_handshake_beyond_250ms():
    client = PolicyClient(connect_timeout_s=5.0)
    websocket = Mock()
    metadata = protocol.build_metadata(policy_hz=30, required_cameras=[])
    websocket.recv.return_value = codec.dumps(metadata)
    seen_open_timeouts = []

    def fake_connect(*args, **kwargs):
        seen_open_timeouts.append(kwargs["open_timeout"])
        return websocket

    with patch("g2_policy_protocol.runtime.client.connect", side_effect=fake_connect):
        client.connect(stop_event=Event())
    assert seen_open_timeouts and seen_open_timeouts[0] > 0.25


def test_infer_stats_records_server_and_policy_stage_timings():
    from g2_policy_protocol.runtime.client import InferStats

    stats = InferStats()
    stats.record_response(
        {
            "server_timing": {
                "queue_ms": 1.5,
                "decode_ms": 2.2,
                "infer_ms": 18.0,
                "total_ms": 22.5,
            },
            "policy_timing": {
                "preprocess_ms": 1.1,
                "sample_ms": 15.4,
                "postprocess_ms": 0.9,
                "infer_ms": 17.4,
            },
        }
    )
    assert stats.server_queue_ms == 1.5
    assert stats.server_decode_ms == 2.2
    assert stats.server_infer_ms == 18.0
    assert stats.server_total_ms == 22.5
    assert stats.policy_ms == 17.4
    assert stats.server_timing["queue_ms"] == 1.5
    assert stats.policy_timing["sample_ms"] == 15.4
