## 是什么
从0到1 实现的一个极简 RAG 系统。使用 Python + bge-small-zh-v1.5 + Faiss + 智谱 glm-4.7-flash 免费大模型 实现。
包括三个核心模块：
- 索引模块：将文档进行索引，生成索引文件
- 检索模块：根据用户输入进行检索，返回匹配的文档
- 生成模块：调用大模型生成答案

## 怎么用
### 不使用RAG 直接调用大模型api
1. 定义环境变量 ZHIPU_API_KEY  [智谱官网ApiKey申请](https://bigmodel.cn/usercenter/proj-mgmt/apikeys)
2. 运行 src/rags/call_llm.py 会向大模型提问：
    >根据参考文档回答问题：下面报告中涉及了哪几个行业的案例以及总结各自面临的挑战？
3. 观察大模型的回答 
    详见日志 [不使用RAG的回答](docs/log/RAG-Off.log)
    ![不使用RAG的回答](docs/RAG-Off-运行效果.png)

### 使用 RAG 再调用大模型api
1. 定义环境变量 DEEPSEEK_API_KEY 
2. 运行 src/main.py 会向大模型提问：
    >根据参考文档回答问题：下面报告中涉及了哪几个行业的案例以及总结各自面临的挑战？
3. 观察大模型的回答 
    详见日志 [使用RAG的回答](docs/log/RAG-On.log)
    ![使用RAG的回答](docs/RAG-On-运行效果.png)

## 后续改进
1. 多文档处理
2. 嵌入模型并行索引
3. 向量数据库持久化
4. 集成到 MCP Server, 提供数据能力
