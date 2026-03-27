from langchain_community.document_loaders import PyPDFLoader  # PDF文档提取
from langchain_text_splitters import RecursiveCharacterTextSplitter  # 文档拆分chunk
from sentence_transformers import SentenceTransformer  # 加载和使用Embedding模型
import faiss  # Faiss向量库
import numpy as np  # 处理嵌入向量数据，用于Faiss向量检索
import os  # 引入操作系统库，后续配置环境变量与获得当前文件路径使用

from src.utils.file_util import get_file_absolute_path

os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 不使用分词并行化操作, 避免多线程或多进程环境中运行多个模型引发冲突或死锁



def load_embedding_model() -> SentenceTransformer:
    """
    加载 bge-small-zh-1.5 模型
    """
    print(f"加载 Embedding 模型中")
    # 构建 bge-small-zh-1.5 模型的绝对路径
    model_path = get_file_absolute_path('bge-small-zh-v1.5', ['rag_app'])
    # 打印模型路径用于调试
    print(f"模型路径：{model_path}")
    # 加载本地模型 bge-small-zh-1.5
    embedding_model = SentenceTransformer(model_path)
    print(f"bge-small-zh-v1.5 模型最大输入长度: {embedding_model.max_seq_length}")
    return embedding_model

# TODO 当前代码未涉及多文档处理、嵌入模型的效率优化与并行处理。
# TODO 此外，Faiss 向量目前仅在内存中存储，未考虑持久化存储问题。
def indexing_process(pdf_file, embedding_model):
    """
    索引流程：加载 pdf 文件--将文件分割为小块--计算这些小块的嵌入向量--把向量存储到 Faiss 向量数据库
    :param pdf_file: 文件路径
    :param embedding_model: 预加载的嵌入模型
    :return: Faiss 嵌入向量索引 和 分割后的文本块原始内容列标
    """
    # PyPDFLoader加载PDF文件，忽略图片提取
    pdf_loader = PyPDFLoader(pdf_file, extract_images=False)

    # 配置 文本分割器 以及 分割文本块参数
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,  # 每个文本块的大小为512字符（非token）
        chunk_overlap=128  # 相邻文本块之间的重叠128字符（非token）
    )

    # 加载PDF文档,提取所有页的文本内容
    pdf_content_list = pdf_loader.load()
    # 将每页的文本内容用换行符连接，合并为PDF文档的完整文本
    pdf_text = "\n".join([page.page_content for page in pdf_content_list])
    print(f"PDF文档的总字符数: {len(pdf_text)}")

    # 将PDF文档文本分割成文本块 Chunk
    chunks = text_splitter.split_text(pdf_text)
    # 文本块转化为嵌入向量列表
    embeddings = []
    for chunk in chunks:
        # normalize_embeddings 表示对嵌入向量进行归一化，用于准确计算相似度
        embedding = embedding_model.encode(chunk, normalize_embeddings = True)
        embeddings.append(embedding)

    print("文本块Chunk转化为嵌入向量完成")

    # 将嵌入向量列表转化为numpy数组，作为Faiss向量库的输入
    embeddings_np = np.array(embeddings, dtype=np.float32)
    # 获取嵌入向量的维度（每个向量的长度）
    dimension = embeddings_np.shape[1]
    # 使用余弦相似度创建FAISS索引
    index = faiss.IndexFlatIP(dimension)
    # 将所有的嵌入向量添加到FAISS索引中 (后续可以用来进行相似性检索)
    # 创建向量 IDs 列表（从 0 开始的连续整数）
    index.add(embeddings_np)  # type: ignore
    # # 转换为 float32 并添加类型忽略注释以消除错误的类型警告
    # index.add(embeddings_np.astype(np.float32))  # type: ignore
    return index, chunks
