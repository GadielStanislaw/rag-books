from typing import List, Dict, Any, Optional
import logging


class RAGSystem:
    """Main RAG system orchestrator"""

    def __init__(self, config: Config):
        self.config = config
        self.logger = self._setup_logging()

        # Initialize components
        self.vector_store = QdrantVectorStore(config)
        self.document_processor = DocumentProcessor(config)
        self.rag_chain = RAGChain(config, self.vector_store)
        self.rag_graph = RAGGraph(config, self.vector_store, self.rag_chain)

        # Ensure collection exists
        self.vector_store.ensure_collection_exists()

        self.logger.info("RAG System initialized successfully")

    def _setup_logging(self) -> logging.Logger:
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        return logging.getLogger(__name__)

    def add_pdf_document(self, file_path: str, metadata: Optional[Dict] = None) -> List[str]:
        """Add PDF document to the system"""
        try:
            self.logger.info(f"Processing PDF: {file_path}")

            # Process PDF
            chunks = self.document_processor.process_pdf(file_path)
            self.logger.info(f"Created {len(chunks)} chunks from PDF")

            # Add to vector store
            document_ids = self.vector_store.add_documents(chunks, metadata)

            self.logger.info(f"Added {len(document_ids)} documents to vector store")
            return document_ids

        except Exception as e:
            self.logger.error(f"Error adding PDF document: {e}")
            raise

    def query(self, question: str, use_graph: bool = True) -> Dict[str, Any]:
        """Query the RAG system"""
        try:
            self.logger.info(f"Processing query: {question}")

            if use_graph:
                result = self.rag_graph.run(question)
            else:
                result = self.rag_chain.run(question)

            self.logger.info("Query processed successfully")
            return result

        except Exception as e:
            self.logger.error(f"Error processing query: {e}")
            raise

    def get_system_info(self) -> Dict[str, Any]:
        """Get system information"""
        return {
            "embedding_model": self.config.EMBEDDING_MODEL,
            "llm_model": self.config.LLM_MODEL,
            "collection_name": self.config.COLLECTION_NAME,
            "chunk_size": self.config.CHUNK_SIZE,
            "chunk_overlap": self.config.CHUNK_OVERLAP,
            "top_k_retrieval": self.config.TOP_K_RETRIEVAL
        }