"""Check the timing boundary without loading either game controller."""

from unittest import TestCase, main

import numpy as np

from cadence import Track, due, RATES


class ObservationTest(TestCase):
    def test_grid(self):
        for rate in RATES:
            ticks = [t for t in range(1500) if due(t, rate)]
            self.assertEqual(ticks, [(50 * k + rate - 1) // rate for k in range(30 * rate)])

    def test_copy(self):
        point = np.array([2.1, -2.7])
        track = Track(2)
        track.update(0, point)[:] = 1e3
        point[:] = -1e3
        np.testing.assert_array_equal(track.update(1), [2.1, -2.7])

    def test_missing_or_early(self):
        track = Track(5)
        with self.assertRaises(ValueError):
            track.update(0)
        track.update(0, [0, 0])
        with self.assertRaises(ValueError):
            track.update(1, [1, 0])
        with self.assertRaises(ValueError):
            track.update(2)

    def test_linear(self):
        track = Track(2, "linear")
        track.update(0, [0, 0])
        for t in range(1, 25):
            np.testing.assert_array_equal(track.update(t), [0, 0])
        track.update(25, [5, 0])
        advance = track.update(26)
        self.assertTrue(5 < advance[0] <= 5.06)
        self.assertEqual(advance[1], 0.0)


if __name__ == "__main__":
    main()
