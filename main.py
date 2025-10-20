import chainlit as cl
from src.config.qdrant_config import Config
from rag_system import RAGSystem
from typing import Dict, Any
import asyncio

# Global RAG system instance
rag_system = None


@cl.on_chat_start
async def start():
    """Initialize the chat session"""
    global rag_system

    # Initialize RAG system
    config = Config()
    rag_system = RAGSystem(config)

    # Send welcome message
    await cl.Message(
        content="""# 🤖 RAG System Chatbot

Welcome! I'm your RAG-powered assistant. I can answer questions based on the documents in my knowledge base.

**Available Commands:**
- Ask any question about the documents
- Use `/info` to see system information
- Use `/upload` to add new PDF documents

How can I help you today?""",
        author="Assistant"
    ).send()


@cl.on_message
async def main(message: cl.Message):
    """Handle incoming messages"""
    global rag_system

    user_message = message.content.strip()

    try:
        # Handle special commands
        if user_message.startswith("/info"):
            info = rag_system.get_system_info()
            info_text = "\n".join([f"**{k}:** {v}" for k, v in info.items()])
            await cl.Message(
                content=f"## System Information\n\n{info_text}",
                author="Assistant"
            ).send()
            return

        elif user_message.startswith("/upload"):
            await cl.Message(
                content="To upload a PDF, please use the file upload feature in the chat interface.",
                author="Assistant"
            ).send()
            return

        # Process regular query
        async with cl.Step(name="Retrieving documents", type="retrieval") as step:
            step.output = "Searching for relevant documents..."

        async with cl.Step(name="Generating response", type="llm") as step:
            result = rag_system.query(user_message)
            step.output = f"Generated response based on {len(result.get('retrieved_documents', []))} documents"

        # Format response with sources
        response = result["response"]
        retrieved_docs = result.get("retrieved_documents", [])

        # Add source information
        if retrieved_docs:
            sources = []
            for i, doc in enumerate(retrieved_docs[:3], 1):  # Show top 3 sources
                source = doc.metadata.get("source", "Unknown")
                page = doc.metadata.get("page", "Unknown")
                sources.append(f"{i}. {source} (Page {page})")

            sources_text = "\n".join(sources)
            response += f"\n\n**Sources:**\n{sources_text}"

        await cl.Message(
            content=response,
            author="Assistant"
        ).send()

    except Exception as e:
        await cl.Message(
            content=f"I apologize, but I encountered an error: {str(e)}",
            author="Assistant"
        ).send()


@cl.on_file_upload(accept=["application/pdf"])
async def handle_file_upload(files: List[cl.File]):
    """Handle PDF file uploads"""
    global rag_system

    for file in files:
        try:
            # Save uploaded file temporarily
            with open(file.name, "wb") as f:
                f.write(file.content)

            # Process the PDF
            async with cl.Step(name="Processing PDF", type="tool") as step:
                document_ids = rag_system.add_pdf_document(file.name)
                step.output = f"Successfully processed and indexed {len(document_ids)} document chunks"

            await cl.Message(
                content=f"✅ Successfully uploaded and processed **{file.name}**!\n\nThe document has been added to my knowledge base and I can now answer questions about it.",
                author="Assistant"
            ).send()

        except Exception as e:
            await cl.Message(
                content=f"❌ Error processing **{file.name}**: {str(e)}",
                author="Assistant"
            ).send()


if __name__ == "__main__":
    # Run the Chainlit app
    import subprocess
    import sys

    # Install requirements if needed
    try:
        import chainlit
    except ImportError:
        print("Installing required packages...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

    # Run the app
    cl.run(debug=True, host="localhost", port=8000)

# main.py - Example usage
"""
Example usage of the RAG system
"""


def main():
    """Main function to demonstrate RAG system usage"""

    # Initialize configuration
    config = Config()

    # Initialize RAG system
    rag_system = RAGSystem(config)

    # Example: Add a PDF document
    # pdf_path = "path/to/your/document.pdf"
    # document_ids = rag_system.add_pdf_document(pdf_path)
    # print(f"Added {len(document_ids)} document chunks")

    # Example: Query the system
    questions = [
        "What is the main topic of the document?",
        "Can you summarize the key findings?",
        "What are the recommendations mentioned?"
    ]

    for question in questions:
        print(f"\nQuestion: {question}")
        result = rag_system.query(question)
        print(f"Answer: {result['response']}")
        print(f"Retrieved {len(result['retrieved_documents'])} documents")


if __name__ == "__main__":
    main()