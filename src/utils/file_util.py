import os


def get_file_absolute_path(file_name: str, sub_dirs: list[str]) -> str:
    """
    获取当前文件所在目录的绝对路径
    :param sub_dirs: 从根目录起的文件夹 按包含顺序 从大到小
    :param file_name: 文件名称
    :return: 文件所在目录的绝对路径
    """
    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))  # 获取 src 目录
    print(f"当前文件所在目录: {current_dir}")
    src_dir = os.path.dirname(current_dir)
    print(f"src 目录: {src_dir}")
    # 获取真正的项目根目录（D:\Projectss\AI\RAG\DarcyAIRAG）
    project_root = os.path.dirname(src_dir)
    print(f"项目根目录: {project_root}")
    # 构建路径列表：项目根目录 + 子目录列表 + 文件名
    path_parts = [project_root]
    if sub_dirs:
        path_parts.extend(sub_dirs)
    path_parts.append(file_name)
    # 使用 * 解包列表传递给 os.path.join
    absolute_path = os.path.join(*path_parts)
    return absolute_path
