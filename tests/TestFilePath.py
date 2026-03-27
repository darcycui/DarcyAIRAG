import unittest

from src.utils.file_util import get_file_absolute_path


class TestRAG(unittest.TestCase):
    """
    测试RAG
    """

    def setUp(self):
        """
        初始化测试用例
        """
        print("开始测试")

    def tearDown(self):
        """
        测试用例结束
        """
        print("测试结束")

    def test_get_file_absolute_path(self):
        pdf_path = get_file_absolute_path('test_lesson2.pdf', ['rag_app'])
        expected_result = r'D:\Projectss\AI\RAG\DarcyAIRAG\rag_app\test_lesson2.pdf'
        self.assertEqual(expected_result, pdf_path)


if __name__ == '__main__':
    unittest.main()
