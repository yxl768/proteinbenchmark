import io
import unittest

from cluster import prot2chat_range_repair_20261106 as repair


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


class RangeRepairTests(unittest.TestCase):
    def setUp(self):
        self.segment = {'path': 'zcw51699/prot2chat/base_model/test.safetensors',
                        'offset': 2, 'bytes': 3, 'file_bytes': 8,
                        'sha256': repair.digest(b'cde')}

    def fetch(self, data, status=206, content_range='bytes 2-4/8'):
        return repair.fetch_segment(self.segment, lambda *a, **k:
                                    Response(data, status, {'Content-Range': content_range}))

    def test_exact_range(self):
        self.assertEqual(self.fetch(b'cde'), b'cde')

    def test_wrong_range_rejected_even_with_matching_bytes(self):
        with self.assertRaises(ValueError):
            self.fetch(b'cde', content_range='bytes 3-5/8')

    def test_corruption_short_and_oversize_rejected(self):
        for data in (b'bad', b'cd', b'cdef'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.fetch(data)

    def test_small_full_response_is_bounded_and_sliced(self):
        self.assertEqual(self.fetch(b'abcdefgh', status=200), b'cde')
        with self.assertRaises(ValueError):
            self.fetch(b'abcdefghi', status=200)

    def test_large_full_response_refused(self):
        self.segment['file_bytes'] = 2 * 1024**3
        with self.assertRaises(ValueError):
            self.fetch(b'cde', status=200)

    def test_path_cannot_leave_author_snapshot(self):
        self.segment['path'] = 'zcw51699/prot2chat/../../something'
        with self.assertRaises(ValueError):
            self.fetch(b'cde')


if __name__ == '__main__':
    unittest.main()
