from src.rags.call_llm import call_llm_api
from src.rags.embedding_index import load_embedding_model, indexing_process
from src.rags.retrieval import retrieval_process
from src.utils.file_util import get_file_absolute_path


def main():
    print("RAG过程开始.")
    query = "下面报告中涉及了哪几个行业的案例以及总结各自面临的挑战？"
    embedding_model = load_embedding_model()
    pdf_path = get_file_absolute_path('test_lesson2.pdf', ['rag_app'])
    # 索引流程：加载PDF文件，分割文本块，计算嵌入向量，存储在FAISS向量库中（内存）
    index, chunks = indexing_process(pdf_path, embedding_model)

    # 检索流程：将用户查询转化为嵌入向量，检索最相似的文本块
    retrieval_chunks = retrieval_process(query, index, chunks, embedding_model)

    # 生成流程：调用Qwen大模型生成响应
    call_llm_api(query, retrieval_chunks)

    print("RAG过程结束.")


if __name__ == '__main__':
    main()
