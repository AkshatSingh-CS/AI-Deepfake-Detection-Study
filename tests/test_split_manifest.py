import csv
import io
import unittest

from examples.check_split_manifest import audit_manifest


HEADER = "sample_id,source_group,split,label\n"
VALID = (
    "r1,g1,train,real\n"
    "f1,g1,train,fake\n"
    "r2,g2,validation,real\n"
    "f2,g2,validation,fake\n"
    "r3,g3,test,real\n"
    "f3,g3,test,fake\n"
)


class SplitManifestTests(unittest.TestCase):
    def test_derivatives_in_same_split_are_allowed_and_counted(self):
        counts = audit_manifest(io.StringIO(HEADER + VALID))
        for split in ("train", "validation", "test"):
            self.assertEqual(counts[split], {"real": 1, "fake": 1})

    def test_source_overlap_is_rejected_even_with_distinct_sample_ids(self):
        with self.assertRaisesRegex(ValueError, "crosses split"):
            audit_manifest(io.StringIO(HEADER + VALID + "f4,g1,test,fake\n"))

    def test_duplicate_sample_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
            audit_manifest(io.StringIO(HEADER + VALID + "r1,g4,train,real\n"))

    def test_missing_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing samples in test"):
            audit_manifest(io.StringIO(HEADER + VALID.split("r3")[0]))

    def test_invalid_rows_are_rejected(self):
        for row in (
            "r4,,test,real\n",
            "r4,g4,dev,fake\n",
            "r4,g4,test,unknown\n",
            "r4,g4,test\n",
            "r4,g4,test,real,extra\n",
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                audit_manifest(io.StringIO(HEADER + VALID + row))

    def test_malformed_quoted_fields_are_rejected(self):
        for row in ('"r4"x,g4,test,real\n', 'r4,"g4"oops,test,real\n'):
            with self.subTest(row=row), self.assertRaises(csv.Error):
                audit_manifest(io.StringIO(HEADER + VALID + row))

    def test_valid_quoted_fields_are_supported(self):
        counts = audit_manifest(io.StringIO(
            HEADER + VALID + '"r,4","g""4",test,real\n'
        ))
        self.assertEqual(counts["test"], {"real": 2, "fake": 1})

    def test_invalid_header_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Expected columns"):
            audit_manifest(io.StringIO("sample_id,split,label\n"))


if __name__ == "__main__":
    unittest.main()
