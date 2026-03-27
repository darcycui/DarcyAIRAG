import traceback

from dashscope.api_entities.dashscope_response import Message
from zai import ZhipuAiClient

from src.utils.api_key_util import get_api_key_zhipu_glm, get_api_key_qwen

# 设置Qwen系列具体模型及对应的调用API密钥，从阿里云百炼大模型服务平台获得
model_name = "glm-4.7-flash"
model_api_key = get_api_key_zhipu_glm()


def call_llm_api(query, chunks):
    """
    生成流程：调用 Qwen 大模型 api，根据查询和文本块生成最终回复
    :param query: 用户查询语句
    :param chunks: 检索到的相关文本块
    :return: 最终回复
    """

    # 构建参考文档内容 格式为：[参考文档1] \n [参考文档2] \n ...
    context = ""
    for i, chunk in enumerate(chunks):
        context += f"[参考文档{i + 1}] \n {chunk} \n\n"

    # 构建生成模型所需的Prompt，包含用户查询和检索到的相关文本块
    prompt = f"根据参考文档回答问题：{query}\n\n{context}"
    print(f"生成模型的Prompt: {prompt}")

    # 准备请求消息，将prompt作为输入
    messages = [Message(role="user", content=prompt)]

    # 调用大模型API云服务生成响应
    try:
        print(f"model_api_key={model_api_key}")
        # 初始化大模型的 API Key
        client = ZhipuAiClient(api_key=model_api_key)
        # 流式获取响应
        responses = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "user", "content": prompt},
            ],
            thinking={
                "type": "false",  # 不启用深度思考模式
            },
            stream=True,  # 使用流式（逐步返回生成的文本）
            max_tokens=65536,  # 最大输出 tokens
            temperature=1.0  # 控制输出的随机性
        )
        # 初始化变量以存储生成的响应内容
        generated_response = ""
        print("生成过程开始:")
        # 逐步获取和处理模型的增量输出
        for chunk in responses:
            if chunk.choices[0].delta.reasoning_content:
                print(chunk.choices[0].delta.reasoning_content, end='', flush=True)

            if chunk.choices[0].delta.content:
                print(chunk.choices[0].delta.content, end='', flush=True)
        print("\n生成过程完成.")
        return generated_response
    except Exception as e:
        print(f"调用大模型API云服务异常: {e}")
        # 打印堆栈
        traceback.print_exc()
        return "抱歉，回答出错。"


if __name__ == '__main__':
    query = "下面报告中涉及了哪几个行业的案例以及总结各自面临的挑战？"
    call_llm_api(query, [])
