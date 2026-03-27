import numpy as np


def retrieval_process(query, index, chunks, embedding_model, top_k = 3):
    """
    检索流程： 将用户查询的 Query 转换为嵌入向量，并在 Faiss 索引中 检索最相似的前 k 个文本块
    :param query: 用户查询语句
    :param index: Faiss 索引
    :param chunks: 原始文本块内容列表
    :param embedding_model: 嵌入模型
    :param top_k: 返回最相似的前 k 个结果
    :return: 最相似的前 k 个结果 及其相似度得分
    """

    # 将查询转化为嵌入向量
    # normalize_embeddings表示对嵌入向量进行归一化
    query_embedding = embedding_model.encode(query, normalize_embeddings =  True)
    # 将嵌入向量转化为numpy数组，并 reshape 为二维数组 (1, 维度)
    query_embedding_np = np.array([query_embedding], dtype=np.float32)

    # 在 Faiss 索引中使用 query_embedding 进行搜索，检索出最相似的前 top_k 个结果。
    # 返回查询向量与每个返回结果之间的相似度得分（在使用余弦相似度时，值越大越相似）
    # 排名列表 distances
    # 最相似的 top_k 个文本块在原始 chunks 列表中的索引列表 indices
    distances, indices = index.search(query_embedding_np, top_k)

    print(f"查询语句: {query}")
    print(f"最相似的前{top_k}个文本块:")

    # 输出查询出的top_k个文本块及其相似度得分

    results = []
    for i in range(top_k):
        # 获取相似文本块的原始内容
        result_chunk = chunks[indices[0][i]]
        print(f"文本块: {result_chunk}")

        # 获取相似文本块的相似度得分
        print(f"相似度得分: {distances[0][i]}")

        # 将相似文本块存储在结果列表中
        results.append(result_chunk)

    print("检索过程完成.")
    return results