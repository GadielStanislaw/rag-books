from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document
import uuid


class QdrantVectorStore:
    """Qdrant vector store implementation for RAG system"""

    def __init__(self, config: Config):
        self.config = config
        self.client = QdrantClient(
            url=config.QDRANT_URL,
            api_key=config.QDRANT_API_KEY
        )
        self.embeddings = OpenAIEmbeddings(
            model=config.EMBEDDING_MODEL,
            openai_api_key=config.OPENAI_API_KEY
        )
        self.collection_name = config.COLLECTION_NAME

    def ensure_collection_exists(self):
        """Ensure the collection exists in Qdrant"""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]

            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.config.EMBEDDING_DIMENSION,
                        distance=Distance.COSINE
                    )
                )
                print(f"Collection '{self.collection_name}' created successfully")
            else:
                print(f"Collection '{self.collection_name}' already exists")
        except Exception as e:
            print(f"Error ensuring collection exists: {e}")

    def add_documents(self, documents: List[Document], metadata: Optional[Dict] = None) -> List[str]:
        """Add documents to the vector store"""
        points = []
        document_ids = []

        for doc in documents:
            # Generate embedding for document content
            embedding = self.embeddings.embed_query(doc.page_content)

            # Generate unique ID
            doc_id = str(uuid.uuid4())
            document_ids.append(doc_id)

            # Prepare metadata
            doc_metadata = doc.metadata.copy() if doc.metadata else {}
            if metadata:
                doc_metadata.update(metadata)

            # Create point
            point = PointStruct(
                id=doc_id,
                vector=embedding,
                payload={
                    "content": doc.page_content,
                    "metadata": doc_metadata
                }
            )
            points.append(point)

        # Upload points to Qdrant
        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )

        return document_ids

    def similarity_search(self, query: str, k: int = 5, filter_conditions: Optional[Dict] = None) -> List[Document]:
        """Perform similarity search"""
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)

        # Prepare filter if provided
        query_filter = None
        if filter_conditions:
            conditions = []
            for key, value in filter_conditions.items():
                conditions.append(
                    FieldCondition(
                        key=f"metadata.{key}",
                        match=MatchValue(value=value)
                    )
                )
            query_filter = Filter(must=conditions)

        # Perform search
        search_results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            query_filter=query_filter,
            limit=k,
            with_payload=True
        )

        # Convert results to Documents
        documents = []
        for result in search_results:
            doc = Document(
                page_content=result.payload["content"],
                metadata=result.payload.get("metadata", {})
            )
            documents.append(doc)

        return documents