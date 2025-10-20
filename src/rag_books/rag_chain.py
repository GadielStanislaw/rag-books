from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from langchain.prompts import ChatPromptTemplate
import json


class RAGChain:
    """RAG chain implementation using LangChain"""

    def __init__(self, config: Config, vector_store: QdrantVectorStore):
        self.config = config
        self.vector_store = vector_store
        self.llm = ChatOpenAI(
            model=config.LLM_MODEL,
            openai_api_key=config.OPENAI_API_KEY,
            temperature=0.3
        )

        # Define the RAG prompt template
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant that answers questions based on the provided context. 
            Use the following pieces of context to answer the user's question. If you don't know the answer based on the context, say so clearly.

            Context:
            {context}
            """),
            ("human", "{question}")
        ])

    def format_documents(self, documents: List) -> str:
        """Format retrieved documents into context string"""
        if not documents:
            return "No relevant documents found."

        formatted_docs = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "Unknown")
            content = doc.page_content.strip()

            formatted_doc = f"Document {i} (Source: {source}, Page: {page}):\n{content}"
            formatted_docs.append(formatted_doc)

        return "\n\n".join(formatted_docs)

    def retrieve_documents(self, query: str, k: int = None) -> List:
        """Retrieve relevant documents"""
        k = k or self.config.TOP_K_RETRIEVAL
        return self.vector_store.similarity_search(query, k=k)

    def generate_response(self, query: str, context: str) -> str:
        """Generate response using LLM"""
        messages = self.prompt_template.format_messages(
            context=context,
            question=query
        )

        response = self.llm.invoke(messages)
        return response.content

    def run(self, query: str, k: int = None) -> Dict[str, Any]:
        """Run the complete RAG pipeline"""
        # Retrieve documents
        retrieved_docs = self.retrieve_documents(query, k)

        # Format context
        context = self.format_documents(retrieved_docs)

        # Generate response
        response = self.generate_response(query, context)

        return {
            "query": query,
            "response": response,
            "retrieved_documents": retrieved_docs,
            "context": context
        }