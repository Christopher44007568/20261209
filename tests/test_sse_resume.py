"""Unit tests for the sse_resume library (stdlib unittest)."""

import unittest

from sse_resume import (
    EventLog,
    ResumeClient,
    SimulatedLink,
    SSEDecoder,
    TrafficMeter,
    encode_event,
)


def feed_all(decoder, payload, chunk_size):
    events = []
    for offset in range(0, len(payload), chunk_size):
        events.extend(decoder.feed(payload[offset : offset + chunk_size]))
    return events


class DecoderTest(unittest.TestCase):
    def test_simple_event(self):
        decoder = SSEDecoder()
        events = decoder.feed(b"data: hello\n\n")
        self.assertEqual([e.data for e in events], ["hello"])
        self.assertEqual(events[0].event_type, "message")

    def test_comment_lines_are_ignored(self):
        decoder = SSEDecoder()
        events = decoder.feed(b": heartbeat\n\n: another\ndata: x\n\n")
        self.assertEqual([e.data for e in events], ["x"])

    def test_multi_line_data_joined_with_newline(self):
        decoder = SSEDecoder()
        events = decoder.feed(b"data: line1\ndata: line2\ndata: line3\n\n")
        self.assertEqual(events[0].data, "line1\nline2\nline3")

    def test_event_id_and_type(self):
        decoder = SSEDecoder()
        events = decoder.feed(b"id: 42\nevent: update\ndata: v\n\n")
        self.assertEqual(events[0].event_id, "42")
        self.assertEqual(events[0].event_type, "update")
        self.assertEqual(decoder.last_event_id, "42")

    def test_id_persists_across_events(self):
        decoder = SSEDecoder()
        decoder.feed(b"id: 7\ndata: a\n\n")
        events = decoder.feed(b"data: b\n\n")
        self.assertEqual(events[0].event_id, "7")

    def test_retry_directive(self):
        decoder = SSEDecoder()
        decoder.feed(b"retry: 1500\n\n")
        self.assertEqual(decoder.retry_ms, 1500)
        decoder.feed(b"retry: not-a-number\n\n")
        self.assertEqual(decoder.retry_ms, 1500)

    def test_half_frame_split_everywhere(self):
        payload = (
            b": ping\n\nid: 1\ndata: one\n\nid: 2\r\nevent: two\r\n"
            b"data: t-w-o\r\n\r\nid: 3\ndata: three\n\n"
        )
        for chunk_size in (1, 2, 3, 5, 7, 64):
            decoder = SSEDecoder()
            events = feed_all(decoder, payload, chunk_size)
            self.assertEqual(
                [(e.event_id, e.data) for e in events],
                [("1", "one"), ("2", "t-w-o"), ("3", "three")],
                f"chunk_size={chunk_size}",
            )
            self.assertEqual(events[1].event_type, "two")

    def test_crlf_split_across_chunks(self):
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data: x\r"), [])
        events = decoder.feed(b"\n\n")
        self.assertEqual([e.data for e in events], ["x"])

    def test_trailing_partial_frame_flushed_on_finish(self):
        decoder = SSEDecoder()
        self.assertEqual(decoder.feed(b"data: tail"), [])
        events = decoder.finish()
        self.assertEqual([e.data for e in events], ["tail"])

    def test_field_without_colon_value_is_empty(self):
        decoder = SSEDecoder()
        events = decoder.feed(b"data\n\n")
        self.assertEqual(events[0].data, "")

    def test_only_one_space_stripped(self):
        decoder = SSEDecoder()
        events = decoder.feed(b"data:  double-space\n\n")
        self.assertEqual(events[0].data, " double-space")


class ExactlyOnceTest(unittest.TestCase):
    def make_log(self, count):
        log = EventLog()
        for i in range(count):
            log.append(f"msg-{i}")
        return log

    def test_resume_delivers_only_missing(self):
        log = self.make_log(10)
        client = ResumeClient()
        link = SimulatedLink(log, chunk_size=4, sleep=False)
        for chunk in link.stream_from(""):
            client.ingest(chunk)
        self.assertEqual(len(client.received), 10)
        log.append("msg-10")
        cursor = client.last_event_id
        for chunk in link.stream_from(cursor):
            client.ingest(chunk)
        self.assertEqual(len(client.received), 11)
        self.assertEqual(client.received[-1].data, "msg-10")
        self.assertEqual(client.duplicates_skipped, 0)

    def test_overlapping_replay_is_deduplicated(self):
        log = self.make_log(10)
        client = ResumeClient()
        link = SimulatedLink(log, chunk_size=1024, sleep=False)
        for chunk in link.stream_from(""):
            client.ingest(chunk)
        # Stale cursor replays events 6..10; all must be skipped.
        for chunk in link.stream_from("000005"):
            client.ingest(chunk)
        self.assertEqual(len(client.received), 10)
        self.assertEqual(client.duplicates_skipped, 5)

    def test_message_consumed_once_across_reconnect(self):
        log = self.make_log(5)
        client = ResumeClient()
        link = SimulatedLink(log, chunk_size=3, sleep=False)
        for chunk in link.stream_from(""):
            client.ingest(chunk)
        log.append("msg-5")
        # Reconnect twice with the same cursor: second replay is all dupes.
        cursor = client.last_event_id
        for chunk in link.stream_from(cursor):
            client.ingest(chunk)
        for chunk in link.stream_from(cursor):
            client.ingest(chunk)
        self.assertEqual(len(client.received), 6)
        self.assertEqual(client.duplicates_skipped, 1)


class TrafficTest(unittest.TestCase):
    def test_meter_accounts_all_wire_bytes(self):
        log = EventLog()
        for i in range(20):
            log.append("x" * 256)
        meter = TrafficMeter()
        link = SimulatedLink(log, meter=meter, chunk_size=9, sleep=False)
        received = b""
        for chunk in link.stream_from("000011"):
            received += chunk
        self.assertEqual(meter.bytes_received, len(received))
        self.assertGreater(meter.bytes_sent, 0)
        missing_content = 9 * 256
        self.assertLessEqual(meter.bytes_received, missing_content * 1.2)

    def test_encoder_overhead_within_budget(self):
        frame = encode_event("x" * 256, "000001")
        self.assertLessEqual(len(frame), 256 * 1.2)


if __name__ == "__main__":
    unittest.main()
