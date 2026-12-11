import unittest

from knowledge.utils.milvus_util import item_names_filter


class MilvusUtilTest(unittest.TestCase):
    def test_item_names_filter_uses_milvus_template_placeholder(self):
        expr, expr_params = item_names_filter(["RS-12 multimeter"])

        self.assertEqual(expr, "item_name in {item_names}")
        self.assertNotIn("@", expr)
        self.assertEqual(expr_params, {"item_names": ["RS-12 multimeter"]})


if __name__ == "__main__":
    unittest.main()
