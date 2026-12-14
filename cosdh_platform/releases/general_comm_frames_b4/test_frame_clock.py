import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'general_comm_events_v1'))
from event_network import MessageNetwork
from frame_clock import FrameClock


def network(rate=None):
    return MessageNetwork(datagram_bytes=1200, rate_mbps=rate,
                          carrier=lambda payload, sender, receiver: (payload, {}))


def send(net, frame, size=100):
    return net.submit(kind='fixture', sender='sender', receiver='receiver',
                      frame=frame, payload=b'x' * size, generated_ms=net.now_ms)


class FrameClockTests(unittest.TestCase):
    def test_unlimited_each_frame_received_before_its_deadline(self):
        net = network()
        seen = []
        clock = FrameClock(net, period_ms=100, deadline_ms=100)
        result = clock.run(3, on_generate=lambda f, t: send(net, f),
                           on_deadline=lambda f, t: seen.append(
                               len(net.available(receiver='receiver', frame=f, deadline_ms=t))))
        self.assertEqual(seen, [1, 1, 1])
        self.assertEqual(result['stopped_ms'], 300)
        self.assertEqual([(e['kind'], e['frame']) for e in clock.events[1:3]],
                         [('generate', 1), ('deadline', 0)])

    def test_next_frame_generated_while_previous_is_transmitting(self):
        net = network(0.001)
        states = []
        def generate(frame, time):
            if frame:
                states.append(net.jobs[0]['state'])
            send(net, frame, 1000)
        seen = []
        result = FrameClock(net, period_ms=100, deadline_ms=100).run(
            3, on_generate=generate, on_deadline=lambda f, t: seen.append(
                len(net.available(receiver='receiver', frame=f, deadline_ms=t))))
        self.assertEqual(states, ['transmitting', 'transmitting'])
        self.assertEqual(seen, [0, 0, 0])
        self.assertEqual(result['stopped_ms'], 300)
        self.assertEqual(result['network']['delivered'], 0)
        self.assertEqual(len(net.jobs), 3)

    def test_exact_deadline_completion_is_available(self):
        # 100 application bytes + one 28-byte fragment header = 1024 bits.
        net = network(0.01024)
        seen = []
        FrameClock(net, period_ms=100, deadline_ms=100).run(
            1, on_generate=lambda f, t: send(net, f),
            on_deadline=lambda f, t: seen.append(len(net.available(receiver='receiver', frame=f, deadline_ms=t))))
        self.assertEqual(seen, [1])

    def test_zero_deadline_allows_unlimited_control_chain(self):
        net = network()
        def generate(frame, time):
            net.submit(kind='request', sender='receiver', receiver='sender',
                       frame=frame, payload=b'request', generated_ms=time,
                       on_delivery=lambda receipt: send(net, frame))
        seen = []
        FrameClock(net, period_ms=100, deadline_ms=0).run(
            1, on_generate=generate,
            on_deadline=lambda f, t: seen.append(len(net.available(receiver='receiver', frame=f, deadline_ms=t))))
        self.assertEqual(seen, [1])

    def test_reject_callback_that_waits_for_future_delivery(self):
        net = network()
        with self.assertRaisesRegex(RuntimeError, 'must not advance'):
            FrameClock(net, period_ms=100, deadline_ms=100).run(
                1, on_generate=lambda f, t: net.advance_to(t + 1),
                on_deadline=lambda f, t: None)

    def test_reject_invalid_settings_and_reuse(self):
        for period, deadline in [(0, 100), (100, -1), (float('inf'), 100)]:
            with self.assertRaises(ValueError):
                FrameClock(network(), period_ms=period, deadline_ms=deadline)
        clock = FrameClock(network(), period_ms=100, deadline_ms=100)
        clock.run(1, on_generate=lambda f, t: None, on_deadline=lambda f, t: None)
        with self.assertRaises(RuntimeError):
            clock.run(1, on_generate=lambda f, t: None, on_deadline=lambda f, t: None)


if __name__ == '__main__':
    unittest.main()
