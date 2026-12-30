import unittest
from flow import np, propose, follow, tiles, priority


class Test(unittest.TestCase):
    def setUp(self):
        self.ct = np.zeros((5, 41, 33), dtype=np.uint8)
        self.mask = np.zeros(self.ct.shape[1:], dtype=np.uint8)
        self.mask[5:12] = 1
        self.mask[20:] = 2

    def test_static(self):
        for result, score, slow, fast in propose(self.ct, self.mask):
            for x in [result, slow, fast]:
                np.testing.assert_array_equal(x, self.mask)
            self.assertFalse((score >= 1024).any())

    def test_unknown(self):
        self.assertTrue((follow(self.ct, self.mask * 0 + 2) == 2).all())

    def test_edge(self):
        x = self.mask * 0
        x[-1, -1] = 1
        self.assertEqual(tiles(x).shape, (3, 3))
        self.assertEqual(priority(x, x * 0)[-1, -1], 1025)

    def test_invalid(self):
        for s in [self.mask + 2, self.mask[1:]]:
            with self.assertRaises(ValueError):
                follow(self.ct, s)
        with self.assertRaises(ValueError):
            follow(self.ct[:1], self.mask)


if __name__ == "__main__":
    unittest.main()
