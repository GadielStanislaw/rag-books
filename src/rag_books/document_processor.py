from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.document_loaders import PyPDFLoader
from langchain.schema import Document
import os


class DocumentProcessor:
    """Document processing class for RAG system"""

    def __init__(self, config: Config):
        self.config = config
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

    def load_pdf(self, file_path: str) -> List[Document]:
        """Load and process PDF document"""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # Add source metadata
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["source_type"] = "pdf"

        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        return self.text_splitter.split_documents(documents)

    def process_pdf(self, file_path: str) -> List[Document]:
        """Complete PDF processing pipeline"""
        documents = self.load_pdf(file_path)
        chunks = self.split_documents(documents)
        return chunks