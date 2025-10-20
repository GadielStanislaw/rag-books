import os
import logging
from typing import List, Optional, Literal
from pathlib import Path

# Core libraries
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings
from langchain.vectorstores import Qdrant
from langchain.schema import Document

# Qdrant client
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# Environment and configuration
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFQdrantIngestion:
    """
    A class to handle PDF ingestion into Qdrant Cloud using LangChain with OpenAI or HuggingFace embeddings.
    variable embedding --> huggingface
    """

    def __init__(
            self,
            qdrant_url: str,
            qdrant_api_key: str,
            collection_name: str = "CS&AI",
            embedding_provider: Literal["openai", "huggingface"] = "huggingface",
            embedding_model: str = None,
            openai_api_key: Optional[str] = None,
            chunk_size: int = 1000,
            chunk_overlap: int = 200
    ):
        """
        Initialize the PDF ingestion system.

        Args:
            qdrant_url: Qdrant Cloud URL
            qdrant_api_key: Qdrant API key
            collection_name: Name of the Qdrant collection
            embedding_provider: "openai" or "huggingface"
            embedding_model: Model name (defaults based on provider)
            openai_api_key: OpenAI API key (required if using OpenAI)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.qdrant_url = qdrant_url
        self.qdrant_api_key = qdrant_api_key
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_provider = embedding_provider

        # Initialize embeddings based on provider
        if embedding_provider == "openai":
            if not openai_api_key:
                raise ValueError("OpenAI API key is required when using OpenAI embeddings")
            os.environ["OPENAI_API_KEY"] = openai_api_key
            model = embedding_model or "text-embedding-3-small"
            self.embeddings = OpenAIEmbeddings(model=model)
            self.vector_size = 1536  # Default for text-embedding-3-small
            logger.info(f"Using OpenAI embeddings: {model}")

        elif embedding_provider == "huggingface":
            model = embedding_model or "sentence-transformers/all-mpnet-base-v2"

            # Set vector sizes for common models
            vector_sizes = {
                "sentence-transformers/all-mpnet-base-v2": 768,
                "sentence-transformers/all-MiniLM-L6-v2": 384,
                "BAAI/bge-large-en-v1.5": 1024,
                "BAAI/bge-base-en-v1.5": 768,
                "BAAI/bge-small-en-v1.5": 384,
                "intfloat/e5-large-v2": 1024,
                "intfloat/e5-base-v2": 768,
                "intfloat/e5-small-v2": 384,
                "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
            }

            self.vector_size = vector_sizes.get(model, 768)  # Default to 768 if unknown

            self.embeddings = HuggingFaceEmbeddings(
                model_name=model,
                model_kwargs={'device': 'cpu'},  # Change to 'cuda' if you have GPU
                encode_kwargs={'normalize_embeddings': True}
            )
            logger.info(f"Using HuggingFace embeddings: {model} (dimension: {self.vector_size})")
        else:
            raise ValueError(f"Unknown embedding provider: {embedding_provider}")

        # Initialize Qdrant client
        self.qdrant_client = QdrantClient(
            url=qdrant_url,
            api_key=qdrant_api_key
        )

        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        logger.info("PDF Qdrant Ingestion system initialized")

    def create_collection(self, vector_size: Optional[int] = None, force_recreate: bool = False):
        """
        Create a Qdrant collection if it doesn't exist.

        Args:
            vector_size: Size of the embedding vectors (uses auto-detected size if None)
            force_recreate: Whether to recreate the collection if it exists
        """
        if vector_size is None:
            vector_size = self.vector_size

        try:
            collections = self.qdrant_client.get_collections()
            collection_exists = any(
                collection.name == self.collection_name
                for collection in collections.collections
            )

            if collection_exists and force_recreate:
                logger.info(f"Deleting existing collection: {self.collection_name}")
                self.qdrant_client.delete_collection(self.collection_name)
                collection_exists = False

            if not collection_exists:
                logger.info(f"Creating collection: {self.collection_name} with vector size {vector_size}")
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"Collection {self.collection_name} created successfully")
            else:
                logger.info(f"Collection {self.collection_name} already exists")

        except Exception as e:
            logger.error(f"Error creating collection: {str(e)}")
            raise

    def load_pdf(self, pdf_path: str) -> List[Document]:
        """
        Load a PDF file and return documents.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of Document objects
        """
        try:
            logger.info(f"Loading PDF: {pdf_path}")
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            logger.info(f"Loaded {len(documents)} pages from {pdf_path}")
            return documents
        except Exception as e:
            logger.error(f"Error loading PDF {pdf_path}: {str(e)}")
            raise

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into smaller chunks.

        Args:
            documents: List of Document objects

        Returns:
            List of split Document objects
        """
        try:
            logger.info(f"Splitting {len(documents)} documents")
            split_docs = self.text_splitter.split_documents(documents)
            logger.info(f"Created {len(split_docs)} chunks")
            return split_docs
        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}")
            raise

    def add_metadata(self, documents: List[Document], pdf_path: str) -> List[Document]:
        """
        Add metadata to documents without including the full local path.

        Args:
            documents: List of Document objects
            pdf_path: Path to the original PDF file

        Returns:
            List of Document objects with enhanced metadata
        """
        pdf_file_name = Path(pdf_path).name
        pdf_stem = Path(pdf_path).stem  # Gets only the file name without extension

        for i, doc in enumerate(documents):
            doc.metadata.update({
                "source": pdf_file_name,
                "book_title": pdf_stem,
                "chunk_id": i,
                "total_chunks": len(documents),
                "embedding_provider": self.embedding_provider
            })
            if "source" in doc.metadata and doc.metadata["source"] != pdf_file_name:
                doc.metadata.pop("source", None)
                doc.metadata["source"] = pdf_file_name

        return documents

    def ingest_pdf(self, pdf_path: str, batch_size: int = 100) -> bool:
        """
        Ingest a single PDF into Qdrant.

        Args:
            pdf_path: Path to the PDF file
            batch_size: Number of documents to process in each batch

        Returns:
            True if successful, False otherwise
        """
        try:
            # Load PDF
            documents = self.load_pdf(pdf_path)

            # Split documents
            split_docs = self.split_documents(documents)

            # Add metadata
            split_docs = self.add_metadata(split_docs, pdf_path)

            # Create Qdrant vectorstore
            vectorstore = Qdrant(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embeddings=self.embeddings
            )

            # Add documents in batches
            logger.info(f"Adding {len(split_docs)} chunks to Qdrant")
            for i in range(0, len(split_docs), batch_size):
                batch = split_docs[i:i + batch_size]
                vectorstore.add_documents(batch)
                logger.info(f"Added batch {i // batch_size + 1}/{(len(split_docs) - 1) // batch_size + 1}")

            logger.info(f"Successfully ingested {pdf_path}")
            return True

        except Exception as e:
            logger.error(f"Error ingesting PDF {pdf_path}: {str(e)}")
            return False

    def ingest_multiple_pdfs(self, pdf_directory: str, pattern: str = "*.pdf") -> dict:
        """
        Ingest multiple PDFs from a directory.

        Args:
            pdf_directory: Directory containing PDF files
            pattern: File pattern to match (default: "*.pdf")

        Returns:
            Dictionary with results for each PDF
        """
        pdf_dir = Path(pdf_directory)
        pdf_files = list(pdf_dir.glob(pattern))

        if not pdf_files:
            logger.warning(f"No PDF files found in {pdf_directory}")
            return {}

        results = {}
        logger.info(f"Found {len(pdf_files)} PDF files to process")

        for pdf_file in pdf_files:
            logger.info(f"Processing: {pdf_file.name}")
            success = self.ingest_pdf(str(pdf_file))
            results[pdf_file.name] = success

        # Summary
        successful = sum(1 for success in results.values() if success)
        logger.info(f"Ingestion complete: {successful}/{len(pdf_files)} files successful")

        return results

    def search_similar(self, query: str, k: int = 5) -> List[Document]:
        """
        Search for similar documents in the Qdrant collection.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of similar documents
        """
        try:
            vectorstore = Qdrant(
                client=self.qdrant_client,
                collection_name=self.collection_name,
                embeddings=self.embeddings
            )

            results = vectorstore.similarity_search(query, k=k)
            logger.info(f"Found {len(results)} similar documents for query: {query}")
            return results

        except Exception as e:
            logger.error(f"Error searching: {str(e)}")
            return []


def main():
    """
    Example usage of the PDF Qdrant Ingestion system with both OpenAI and HuggingFace.
    """

    # Example 1: Using OpenAI embeddings
    print("\n" + "=" * 50)
    print("EXAMPLE 1: Using OpenAI Embeddings")
    print("=" * 50)

    config_openai = {
        "qdrant_url": os.getenv("QDRANT_URL"),
        "qdrant_api_key": os.getenv("QDRANT_API_KEY"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "collection_name": "pdf_books_openai",
        "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small"
    }

    # ingestion_openai = PDFQdrantIngestion(**config_openai)
    # ingestion_openai.create_collection(force_recreate=False)
    # ingestion_openai.ingest_pdf("path/to/your/document.pdf")

    # Example 2: Using HuggingFace embeddings (FREE!)
    print("\n" + "=" * 50)
    print("EXAMPLE 2: Using HuggingFace Embeddings (FREE)")
    print("=" * 50)

    config_huggingface = {
        "qdrant_url": os.getenv("QDRANT_URL"),
        "qdrant_api_key": os.getenv("QDRANT_API_KEY"),
        "collection_name": "pdf_books_huggingface_1024",
        "embedding_provider": "huggingface",
        # Choose from these free models:
        # "sentence-transformers/all-mpnet-base-v2" (768d) - Good balance
        # "sentence-transformers/all-MiniLM-L6-v2" (384d) - Fast and light
        # "BAAI/bge-large-en-v1.5" (1024d) - High quality
        # "intfloat/e5-large-v2" (1024d) - High quality
        "embedding_model": "BAAI/bge-large-en-v1.5"
    }

    ingestion_hf = PDFQdrantIngestion(**config_huggingface)
    ingestion_hf.create_collection(force_recreate=False)

    # Ingest a single PDF
    success = ingestion_hf.ingest_pdf(
        "/home/gady/PycharmProjects/RAG_Books/books/WEF_Artificial_Intelligence_and_Cybersecurity_Balancing_Risks_and_Rewards_2025.pdf"
    )

    # Example 3: Ingest multiple PDFs from directory
    # results = ingestion_hf.ingest_multiple_pdfs("/home/gady/PycharmProjects/RAG_Books/books/")

    # Example 4: Search for similar content
    # results = ingestion_hf.search_similar("artificial intelligence", k=5)
    # for doc in results:
    #     print(f"Source: {doc.metadata.get('source')}")
    #     print(f"Content: {doc.page_content[:200]}...")
    #     print("-" * 50)


if __name__ == "__main__":
    main()