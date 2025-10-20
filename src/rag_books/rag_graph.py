from typing import Dict, Any, List, TypedDict
from langgraph.graph import Graph, END
from langgraph.prebuilt import ToolExecutor
import operator


class RAGState(TypedDict):
    """State definition for RAG graph"""
    query: str
    retrieved_documents: List[Any]
    context: str
    response: str
    metadata: Dict[str, Any]


class RAGGraph:
    """LangGraph implementation for RAG system"""

    def __init__(self, config: Config, vector_store: QdrantVectorStore, rag_chain: RAGChain):
        self.config = config
        self.vector_store = vector_store
        self.rag_chain = rag_chain
        self.graph = self._build_graph()

    def retrieve_node(self, state: RAGState) -> RAGState:
        """Retrieval node"""
        query = state["query"]
        retrieved_docs = self.rag_chain.retrieve_documents(query)

        state["retrieved_documents"] = retrieved_docs
        state["metadata"] = {
            "num_retrieved": len(retrieved_docs),
            "retrieval_method": "similarity_search"
        }

        return state

    def context_node(self, state: RAGState) -> RAGState:
        """Context formatting node"""
        documents = state["retrieved_documents"]
        context = self.rag_chain.format_documents(documents)

        state["context"] = context
        return state

    def generation_node(self, state: RAGState) -> RAGState:
        """Response generation node"""
        query = state["query"]
        context = state["context"]

        response = self.rag_chain.generate_response(query, context)
        state["response"] = response

        return state

    def _build_graph(self) -> Graph:
        """Build the RAG workflow graph"""
        workflow = Graph()

        # Add nodes
        workflow.add_node("retrieve", self.retrieve_node)
        workflow.add_node("context", self.context_node)
        workflow.add_node("generate", self.generation_node)

        # Add edges
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "context")
        workflow.add_edge("context", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def run(self, query: str) -> Dict[str, Any]:
        """Run the RAG graph"""
        initial_state = RAGState(
            query=query,
            retrieved_documents=[],
            context="",
            response="",
            metadata={}
        )

        result = self.graph.invoke(initial_state)
        return result