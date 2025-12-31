#!/usr/bin/env python
"""
RAG系统演示脚本
清晰流程：初始化 → 加载已有文档 → 构建索引 → 交互问答
（要求：data/ 目录下必须存在 .txt/.pdf/.docx 文档）
"""

import os
import sys
from pathlib import Path
from rag_system import RAGSystem


def check_and_load_documents(rag: RAGSystem, data_dir: str = "data") -> None:
    """检查 data/ 目录并加载所有支持的文档，失败则退出"""
    data_path = Path(data_dir)
    
    # 检查目录是否存在
    if not data_path.exists():
        print(f"❌ 错误：文档目录 '{data_dir}' 不存在")
        print(f"💡 请创建该目录并将文档（.txt/.pdf/.docx）放入其中")
        sys.exit(1)
    
    # 查找支持的文档
    supported_ext = {'.txt', '.pdf', '.docx'}
    docs = [f for f in data_path.rglob('*') if f.is_file() and f.suffix.lower() in supported_ext]
    
    if not docs:
        print(f"❌ 错误：目录 '{data_dir}' 中无支持的文档")
        print("💡 支持格式：.txt, .pdf, .docx")
        print(f"🔍 当前目录内容：{[f.name for f in data_path.iterdir()] if data_path.exists() else '空'}")
        sys.exit(1)
    
    print(f"✅ 找到 {len(docs)} 个文档：{[f.name for f in docs]}")
    
    # 加载文档
    print("\n📂 正在加载文档...")
    try:
        rag.load_documents_from_directory(data_dir)
        if not rag.documents:
            raise RuntimeError("文档加载完成，但未成功解析任何内容（可能文档为空或格式不兼容）")
        print(f"✓ 成功加载 {len(rag.documents)} 份文档")
    except Exception as e:
        print(f"❌ 文档加载失败: {e}")
        sys.exit(1)


def initialize_rag(config_path: str = "config.yaml") -> RAGSystem:
    """初始化 RAG 系统实例"""
    print("\n⚙️  正在初始化 RAG 系统...")
    
    # 检查配置文件
    if config_path and not os.path.exists(config_path):
        print(f"⚠ 配置文件不存在: {config_path}")
        config_path = None  # 允许 RAGSystem 处理（取决于其实现）
    
    try:
        rag = RAGSystem(config_path=config_path, vector_store_type="chroma")
        print("✓ RAG系统初始化成功")
        return rag
    except Exception as e:
        print(f"❌ 初始化失败: {e}")
        print("\n📌 解决建议：")
        print("  • 使用 OpenAI？→ 设置环境变量：export OPENAI_API_KEY='sk-xxx'")
        print("  • 使用 Ollama？→ 确保 `ollama serve` 运行中，且模型已 pull（如 `ollama pull qwen2`）")
        print("  • 自定义配置？→ 创建 config.yaml（参考项目文档）")
        sys.exit(1)


def build_vector_store(rag: RAGSystem):
    """构建向量数据库"""
    print("\n🧠 正在构建向量数据库（文档分块 → 向量化 → 存储）...")
    try:
        rag.build_vector_store()
        print("✓ 向量数据库构建完成")
    except Exception as e:
        print(f"❌ 向量库构建失败: {e}")
        sys.exit(1)


def interactive_query(rag: RAGSystem):
    """启动交互式问答循环"""
    print("\n" + "="*60)
    print("🚀 RAG 系统已就绪！输入问题开始对话")
    print("="*60)
    print("\n💡 示例问题（可根据您的文档调整）：")
    examples = [
        "请总结文档的主要内容",
        "文档中提到了哪些关键技术？",
        "根据文档，XXX 是如何工作的？",
        "列出文档中的三个核心观点"
    ]
    for i, q in enumerate(examples, 1):
        print(f"  {i}. {q}")
    print("\n🔹 输入 'quit' / 'exit' / Ctrl+C 退出")
    print("-"*60)

    while True:
        try:
            question = input("\n❓ 问题: ").strip()
            
            # 退出指令
            if question.lower() in {'quit', 'exit', '退出'}:
                print("\n🌟 感谢使用！再见～")
                break
            
            if not question:
                continue
            
            # 查询
            print("🔍 正在检索并生成答案...")
            result = rag.query(question, return_sources=True)
            
            # 输出答案
            print(f"\n✅ 回答：\n{result['answer']}\n")
            
            # 输出参考来源（精简显示）
            if result.get('sources'):
                print("📚 参考片段：")
                for i, src in enumerate(result['sources'], 1):
                    content = src['content'].replace('\n', ' ').strip()
                    source = src['metadata'].get('source', '未知')
                    print(f"  [{i}] {content} (来源: {Path(source).name})")
            print("-"*60)
            
        except KeyboardInterrupt:
            print("\n\n👋 中断退出。再见！")
            break
        except Exception as e:
            print(f"\n❌ 查询出错: {type(e).__name__}: {e}")
            print("🔧 请检查：网络 / 模型服务 / 向量库状态")


def main():
    """主流程：初始化 → 加载文档 → 构建 → 交互"""
    print("=" * 60)
    print("🤖 RAG (检索增强生成) 系统演示")
    print("=" * 60)
    print("📌 要求：data/ 目录下必须存在 .txt/.pdf/.docx 文档")
    print()

    # Step 1: 初始化系统
    rag = initialize_rag()
    
    # Step 2: 严格检查并加载已有文档（不生成）
    check_and_load_documents(rag)
    
    # Step 3: 构建向量库
    build_vector_store(rag)
    
    # Step 4: 交互问答
    interactive_query(rag)


if __name__ == "__main__":
    main()