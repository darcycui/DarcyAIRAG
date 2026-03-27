import unittest

from src.rags.call_llm import call_llm_api
from src.rags.embedding_index import load_embedding_model, indexing_process
from src.rags.retrieval import retrieval_process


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

    def test_rag_call_llm_api(self):
        call_llm_api("下面报告中涉及了哪几个行业的案例以及总结各自面临的挑战？", [])


if __name__ == '__main__':
    unittest.main()
