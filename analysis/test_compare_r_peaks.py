import unittest

import numpy as np

from analysis.compare_r_peaks import detect_threshold, match_peaks, window_metrics


class PeakComparisonTest(unittest.TestCase):
    def test_detects_r_peaks_and_rejects_smaller_waves(self):
        time = np.arange(0, 10, 0.005)
        peaks = np.arange(200, 1801, 200)
        ecg = 0.15 * np.sin(2 * np.pi * 0.3 * time)
        for peak in peaks:
            ecg += np.exp(-0.5 * ((time - time[peak]) / 0.012) ** 2)
            ecg += 0.18 * np.exp(-0.5 * ((time - time[peak] - 0.30) / 0.025) ** 2)
        np.testing.assert_array_equal(detect_threshold(ecg, 200), peaks)

    def test_matches_once_and_keeps_unmatched_peaks(self):
        self.assertEqual(list(match_peaks([1, 2, 3], [0.94, 1.02, 2.03, 2.04], 0.05)),
                         [(None, 0.94), (1, 1.02), (2, 2.03), (None, 2.04), (3, None)])

    def test_rmssd_does_not_bridge_rejected_interval(self):
        rr = np.array([950., 1050., 500., 1050., 950.])
        peaks = np.r_[0., np.cumsum(rr) / 1000]
        total, accepted, sdnn, rmssd = window_metrics(peaks, 0, 300)
        self.assertEqual((total, accepted), (5, 4))
        self.assertAlmostEqual(sdnn, np.std([950, 1050, 1050, 950], ddof=1))
        self.assertAlmostEqual(rmssd, 100)


if __name__ == "__main__":
    unittest.main()
