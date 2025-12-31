#!/usr/bin/env python
"""
RAG (检索增强生成) 系统核心实现
适配 LangChain >= 0.1.0 (模块已拆分)
✅ 已修复 ChromaDB telemetry 报错 & top_k 警告问题
"""

# ✅【关键修复 1】在任何 import 之前禁用 Chroma telemetry！
import os
os.environ["ANONYMIZED_TELEMETRY"] = "false"  # ChromaDB 0.4.x+ 识别小写 "false"
os.environ["TELEMETRY"] = "false"              # 兼容旧版 ChromaDB
# 可选：禁用 posthog（根本解决 capture() 参数问题）
os.environ["POSTHOG_DISABLED"] = "1"

# 现在安全导入其他模块
import yaml
from typing import List, Optional, Dict, Any
from pathlib import Path

# ✅ 新版 LangChain 模块路径
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma, FAISS
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_core.documents import Document

# Ollama支持
try:
    from langchain_community.llms import Ollama
    from langchain_community.embeddings import OllamaEmbeddings
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False


class RAGSystem:
    """RAG系统主类"""
    
    def __init__(
        self,
        config_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
        llm_provider: Optional[str] = None,
        llm_model: Optional[str] = None,
        vector_store_type: Optional[str] = None,
        persist_directory: Optional[str] = None
    ):
        """
        初始化RAG系统
        
        Args:
            config_path: 配置文件路径
            embedding_model: 嵌入模型名称
            llm_provider: LLM提供商 ("openai" 或 "local" 或 "ollama")
            llm_model: LLM模型名称
            vector_store_type: 向量数据库类型 ("chroma" 或 "faiss")
            persist_directory: 向量数据库持久化目录
        """
        # 加载配置
        # 首先尝试从提供的配置文件路径加载配置
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        else:
            # 如果配置文件不存在或未提供，则使用默认配置
            raise ValueError("配置文件不存在或未提供。请检查配置文件路径。")
        
        # 覆盖配置参数
        # 根据传入的参数覆盖配置文件中的默认值
        if embedding_model:
            self.config['embedding']['model_name'] = embedding_model
        if llm_provider:
            self.config['llm']['provider'] = llm_provider
        if llm_model:
            self.config['llm']['model_name'] = llm_model
        if vector_store_type:
            self.config['vector_store']['type'] = vector_store_type
        if persist_directory:
            self.config['vector_store']['persist_directory'] = persist_directory
        
        # 初始化RAG系统的核心组件
        # 按顺序初始化各个组件：嵌入模型、LLM、文本分割器、向量数据库
        self._init_embeddings()  # 初始化嵌入模型，用于将文本转换为向量
        self._init_llm()         # 初始化大语言模型，用于生成答案
        self._init_text_splitter()  # 初始化文本分割器，用于将文档分块
        self._init_vector_store()   # 初始化向量数据库，用于存储和检索向量
        
        self.documents = []
        self.retrieval_chain = None
    
    
    def _init_embeddings(self):
        """
        初始化嵌入模型
        根据配置文件中的提供商设置初始化相应的嵌入模型
        支持 HuggingFace 和 Ollama 两种嵌入模型提供商
        """
        # 从配置中获取嵌入模型配置
        embedding_config = self.config['embedding']
        # 获取嵌入模型提供商（默认为 huggingface）
        provider = embedding_config.get('provider', 'huggingface')
        
        if provider == 'ollama':
            if not OLLAMA_AVAILABLE:
                raise ImportError("使用Ollama embedding需要安装langchain-community。请运行: pip install langchain-community")
            
            model_name = embedding_config['model_name']
            base_url = embedding_config.get('base_url', 'http://localhost:11434')
            
            self.embeddings = OllamaEmbeddings(
                model=model_name,
                base_url=base_url
            )
            print(f"✓ Ollama嵌入模型已加载: {model_name}")
        
        elif provider == 'huggingface':
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_config['model_name'],
                model_kwargs={'device': embedding_config.get('device', 'cpu')},
                encode_kwargs={'normalize_embeddings': embedding_config.get('normalize_embeddings', True)}
            )
            print(f"✓ HuggingFace嵌入模型已加载: {embedding_config['model_name']}")
        
        else:
            raise ValueError(f"不支持的嵌入模型提供商: {provider}")
    
    def _init_llm(self):
        """
        初始化大语言模型（LLM）
        根据配置文件中的提供商设置初始化相应的LLM
        支持 OpenAI、Ollama 和 本地模型 三种提供商
        """
        # 从配置中获取LLM配置
        llm_config = self.config['llm']
        # 获取LLM提供商
        provider = llm_config['provider']
        
        if provider == 'openai':
            api_key = llm_config.get('api_key') or os.getenv('OPENAI_API_KEY')
            if not api_key:
                raise ValueError("OpenAI API密钥未设置。请在config.yaml中设置或设置OPENAI_API_KEY环境变量。")
            
            self.llm = ChatOpenAI(
                model_name=llm_config['model_name'],
                temperature=llm_config.get('temperature', 0.7),
                max_tokens=llm_config.get('max_tokens', 1000),
                api_key=api_key
            )
            print(f"✓ LLM已初始化: {llm_config['model_name']} (OpenAI)")
        
        elif provider == 'ollama':
            if not OLLAMA_AVAILABLE:
                raise ImportError("使用Ollama需要安装langchain-community。请运行: pip install langchain-community")
            
            model_name = llm_config['model_name']
            base_url = llm_config.get('base_url', 'http://localhost:11434')
            temperature = llm_config.get('temperature', 0.7)
            
            self.llm = Ollama(
                model=model_name,
                base_url=base_url,
                temperature=temperature
            )
            print(f"✓ LLM已初始化: {model_name} (Ollama)")
        
        elif provider == 'local':
            # 本地模型加载（示例，需要根据实际模型调整）
            try:
                from langchain_community.llms import HuggingFacePipeline
                from transformers import pipeline
                
                model_name = llm_config['model_name']
                pipe = pipeline(
                    "text-generation",
                    model=model_name,
                    device_map="auto",
                    max_length=llm_config.get('max_tokens', 1000),
                    temperature=llm_config.get('temperature', 0.7),
                    return_full_text=False
                )
                self.llm = HuggingFacePipeline(pipeline=pipe)
                print(f"✓ LLM已初始化: {model_name} (本地)")
            except ImportError:
                raise ImportError("使用本地模型需要安装 transformers 和 accelerate")
        
        else:
            raise ValueError(f"不支持的LLM提供商: {provider}")
    
    def _init_text_splitter(self):
        """初始化文本分割器"""
        doc_config = self.config['document']
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=doc_config['chunk_size'],
            chunk_overlap=doc_config['chunk_overlap'],
            separators=doc_config.get('separators', ['\n\n', '\n', ' ', ''])
        )
    
    def _init_vector_store(self):
        """初始化向量数据库占位符"""
        self.vector_store = None
        self.vector_store_type = self.config['vector_store']['type']
        self.persist_directory = self.config['vector_store']['persist_directory']
    
    def load_documents(self, file_path: str, file_type: Optional[str] = None):
        """
        加载文档
        支持TXT、PDF、DOCX三种格式的文档加载
        
        Args:
            file_path: 文件路径
            file_type: 文件类型 ("txt", "pdf", "docx")，如果为None则自动检测
        """
        # 将文件路径转换为Path对象，便于处理
        path = Path(file_path)
        
        # 检查文件是否存在
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")
        
        # 自动检测文件类型
        # 如果未指定文件类型，则从文件扩展名推断
        if file_type is None:
            file_type = path.suffix.lower().lstrip('.')
        
        # 根据文件类型选择相应的加载方法
        if file_type == 'txt':
            # 加载纯文本文件
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
        elif file_type == 'pdf':
            # 加载PDF文件，提取所有页面的文本内容
            from pypdf import PdfReader
            reader = PdfReader(path)
            text = '\n'.join([page.extract_text() or '' for page in reader.pages])
        elif file_type == 'docx':
            # 加载Word文档，提取所有段落的文本内容
            from docx import Document as DocxDocument
            doc = DocxDocument(path)
            text = '\n'.join([para.text for para in doc.paragraphs])
        else:
            # 如果文件类型不支持，抛出异常
            raise ValueError(f"不支持的文件类型: {file_type}")
        
        # 创建LangChain文档对象，包含文本内容和元数据
        doc = Document(
            page_content=text,  # 文档的文本内容
            metadata={'source': str(path), 'file_type': file_type}  # 包含源文件路径和类型
        )
        # 将文档添加到文档列表中
        self.documents.append(doc)
        print(f"✓ 文档已加载: {path.name} ({len(text)} 字符)")
    
    def load_documents_from_directory(self, directory: str):
        """从目录加载所有支持的文档"""
        dir_path = Path(directory)
        supported_extensions = {'.txt', '.pdf', '.docx'}
        
        for file_path in dir_path.rglob('*'):
            if file_path.suffix.lower() in supported_extensions:
                try:
                    self.load_documents(str(file_path))
                except Exception as e:
                    print(f"⚠ 加载文件失败 {file_path.name}: {e}")
    
    def build_vector_store(self):
        """
        构建向量数据库
        将加载的文档分割成块，然后转换为向量并存储在向量数据库中
        支持Chroma和FAISS两种向量数据库
        """
        # 检查是否有文档需要处理
        if not self.documents:
            raise ValueError("没有文档可处理。请先加载文档。")
        
        # 使用文本分割器将文档分割成小块
        # 这是为了确保大文档可以被嵌入模型处理，并提高检索精度
        print("正在分割文档...")
        texts = self.text_splitter.split_documents(self.documents)
        print(f"✓ 文档已分割为 {len(texts)} 个块")
        # 调试：打印前2个chunk长度
        for i, t in enumerate(texts[:2]):
            print(f"  Chunk {i+1}: {len(t.page_content)} 字符 (预览: {t.page_content[:60]}...)")
        
        # 创建向量数据库
        print("正在构建向量数据库...")
        if self.vector_store_type == 'chroma':
            # ✅【关键修复 2】确保目录干净，避免旧数据干扰
            # 在创建新的Chroma数据库前，先清理旧的数据库目录
            if os.path.exists(self.persist_directory):
                import shutil
                shutil.rmtree(self.persist_directory)
            os.makedirs(self.persist_directory, exist_ok=True)
            
            # 使用文档和嵌入模型创建Chroma向量数据库
            # Chroma会自动将向量持久化到指定目录
            self.vector_store = Chroma.from_documents(
                documents=texts,  # 分割后的文档块
                embedding=self.embeddings,  # 嵌入模型
                persist_directory=self.persist_directory,  # 持久化目录
                collection_name=self.config['vector_store']['collection_name']  # 集合名称
            )
            print(f"✓ Chroma 向量数据库已构建并持久化到: {self.persist_directory}")
        
        elif self.vector_store_type == 'faiss':
            # 使用文档和嵌入模型创建FAISS向量数据库
            self.vector_store = FAISS.from_documents(
                documents=texts,  # 分割后的文档块
                embedding=self.embeddings  # 嵌入模型
            )
            # 保存FAISS索引到本地目录
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vector_store.save_local(self.persist_directory)
            print(f"✓ FAISS 向量数据库已构建并保存到: {self.persist_directory}")
        
        else:
            # 如果向量数据库类型不支持，抛出异常
            raise ValueError(f"不支持的向量数据库类型: {self.vector_store_type}")
        
        print(f"✓ 向量数据库已构建: {self.vector_store_type} ({len(texts)} 个向量)")
        
        # 创建检索增强生成链，用于后续的查询处理
        self._create_retrieval_chain()
    
    def _create_retrieval_chain(self):
        """创建检索增强生成链"""
        # 创建提示词模板
        prompt_template = self.config.get('prompt_template', 
            "基于以下上下文信息回答问题：\n\n上下文：\n{context}\n\n问题：{question}\n\n回答：")
        
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        # 获取实际向量数量（用于动态调整 k）
        try:
            if self.vector_store_type == 'chroma':
                # Chroma 0.4.x+
                n_vectors = len(self.vector_store.get()['ids'])
            else:  # FAISS
                n_vectors = len(self.vector_store.index_to_docstore_id)
        except:
            n_vectors = 0
        
        # 动态设置 k：不超过实际向量数
        config_top_k = self.config['retrieval']['top_k']
        actual_top_k = min(config_top_k, n_vectors) if n_vectors > 0 else 1
        if actual_top_k < config_top_k:
            print(f"⚠ 向量库仅含 {n_vectors} 个向量，top_k 从 {config_top_k} 降为 {actual_top_k}")
        
        # 创建检索器
        # 使用动态调整后的top_k值创建检索器，确保不会超过向量库中的实际向量数量
        retriever = self.vector_store.as_retriever(
            search_kwargs={'k': actual_top_k}
        )
        
        # 创建检索QA链
        try:
            self.retrieval_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True,
                chain_type_kwargs={"prompt": prompt}
            )
            print("✓ 检索增强生成链已创建")
        except Exception as e:
            # 如果失败，尝试不使用prompt的方式
            print(f"⚠ 使用默认提示词创建链: {e}")
            self.retrieval_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True
            )
            print("✓ 检索增强生成链已创建（使用默认提示词）")
    
    def query(self, question: str, top_k: Optional[int] = None, return_sources: bool = True) -> Dict[str, Any]:
        """
        查询RAG系统
        根据用户提出的问题，在向量数据库中检索相关信息，并使用LLM生成答案
        
        Args:
            question: 用户提出的问题
            top_k: 检索文档数量（覆盖配置中的默认值）
            return_sources: 是否在返回结果中包含源文档信息
        
        Returns:
            包含答案和源文档信息的字典
        """
        # 检查检索链是否已初始化
        if self.retrieval_chain is None:
            raise ValueError("向量数据库未构建。请先调用 build_vector_store()。")
        
        # ✅【关键修复 3】动态调整 top_k：不能超过实际向量数
        # 获取向量数据库中的实际向量数量，用于动态调整top_k值
        try:
            if self.vector_store_type == 'chroma':
                # 对于Chroma数据库，获取向量ID的数量
                n_vectors = len(self.vector_store.get()['ids'])
            else:  # FAISS
                # 对于FAISS数据库，获取索引到文档存储ID的数量
                n_vectors = len(self.vector_store.index_to_docstore_id)
        except:
            # 如果获取向量数量失败，使用默认值
            n_vectors = 1  # 默认至少1
        
        # 确定实际使用的top_k值
        if top_k is None:
            # 如果未指定top_k，则使用配置中的默认值
            top_k = self.config['retrieval']['top_k']
        # 确保top_k不超过实际向量数量
        actual_top_k = min(top_k, n_vectors) if n_vectors > 0 else 1
        
        # 如果实际使用的top_k与请求的不一致，打印提示信息
        if actual_top_k != top_k:
            print(f"ℹ 请求 top_k={top_k}，但向量库仅含 {n_vectors} 个向量 → 实际使用 top_k={actual_top_k}")
        
        # 创建临时检索器（每次查询新建，保证线程安全）
        # 使用动态调整后的top_k值创建检索器
        retriever = self.vector_store.as_retriever(search_kwargs={'k': actual_top_k})
        # 重建检索链（避免修改原始链的检索器）
        if hasattr(self.retrieval_chain, 'chain'):
            # LangChain 新版 RetrievalQA 有 .chain
            chain = self.retrieval_chain.chain
        else:
            chain = self.retrieval_chain
        
        # 使用新的检索器创建临时检索链
        # 这样可以避免修改原始检索链，同时支持动态top_k
        from langchain.chains import RetrievalQA
        temp_chain = RetrievalQA.from_chain_type(
            llm=self.llm,  # 使用当前初始化的LLM
            chain_type="stuff",  # 使用"stuff"方式将所有检索到的文档内容传递给LLM
            retriever=retriever,  # 使用动态创建的检索器
            return_source_documents=True,  # 返回源文档用于溯源
            chain_type_kwargs={"prompt": chain.prompt} if hasattr(chain, 'prompt') else {}  # 保持原始提示词
        )
        
        # 执行查询
        # 使用临时创建的链进行查询，避免修改原始链的检索器
        try:
            # 首先尝试使用标准的invoke方法
            result = temp_chain.invoke({"query": question})
        except Exception as e:
            # 如果invoke方法失败，尝试备用的run方法
            print(f"⚠ 查询时出现错误，尝试备用方式: {e}")
            try:
                # 使用备用的run方法执行查询
                result = temp_chain.run(question)
                # 为备用方法的结果格式化
                result = {'result': result, 'source_documents': []}
            except Exception as e2:
                # 如果所有方法都失败，返回错误信息
                return {
                    'answer': f"查询失败: {str(e2)}",
                    'question': question,
                    'sources': []
                }
        
        # 构建响应字典
        response = {
            'answer': result['result'],  # 从LLM获得的答案
            'question': question  # 用户原始问题
        }
        
        # 如果需要返回源文档信息
        if return_sources:
            # 从查询结果中提取源文档信息，并限制每个文档内容的长度
            response['sources'] = [
                {
                    # 限制每个源文档内容长度为200字符，超过则截断并添加省略号
                    'content': (doc.page_content[:200] + '...') if len(doc.page_content) > 200 else doc.page_content,
                    'metadata': doc.metadata  # 保留文档的元数据信息
                }
                for doc in result.get('source_documents', [])  # 遍历所有源文档
            ]
        
        return response
    
    def search_similar(self, query: str, top_k: int = 5) -> List[Document]:
        """
        搜索相似文档（不生成回答）
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
        
        Returns:
            相似文档列表
        """
        if self.vector_store is None:
            raise ValueError("向量数据库未构建。请先调用 build_vector_store()。")
        
        # 动态调整 top_k
        try:
            if self.vector_store_type == 'chroma':
                n_vectors = len(self.vector_store.get()['ids'])
            else:
                n_vectors = len(self.vector_store.index_to_docstore_id)
            top_k = min(top_k, n_vectors) if n_vectors > 0 else 1
        except:
            pass
        
        return self.vector_store.similarity_search(query, k=top_k)
    
    def clear_vector_store(self):
        """清空向量数据库"""
        if os.path.exists(self.persist_directory):
            import shutil
            shutil.rmtree(self.persist_directory)
            print(f"✓ 向量数据库已清空: {self.persist_directory}")
        self.vector_store = None
        self.retrieval_chain = None
