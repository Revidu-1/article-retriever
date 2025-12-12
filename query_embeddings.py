"""
Script to query the Pinecone vector database for similar articles.
"""
import os
from dotenv import load_dotenv
from pinecone import Pinecone
from openai import OpenAI

# Load environment variables
load_dotenv()

# Initialize clients
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Configuration
INDEX_NAME = "article-embeddings"
TOP_K = 5  


def get_embedding(text: str) -> list:
    """Generate embedding for text using OpenAI."""
    response = openai_client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding


def query_articles(query_text: str, top_k: int = TOP_K):
    """Query Pinecone for similar articles."""
    # Connect to index
    index = pc.Index(INDEX_NAME)
    
    # Generate embedding for query
    query_embedding = get_embedding(query_text)
    
    # Query Pinecone
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    return results


def display_results(query_text: str, results):
    """Display query results in a formatted way."""
    print("\n" + "="*80)
    print(f" Query: '{query_text}'")
    print("="*80)
    print(f"\nFound {len(results.matches)} similar articles:\n")
    
    for i, match in enumerate(results.matches, 1):
        print(f"{i}. {match.metadata['title']}")
        print(f"   Author: {match.metadata['author']}")
        print(f"   Category: {match.metadata['category']}")
        print(f"   Similarity Score: {match.score:.4f}")
        print(f"   Preview: {match.metadata['content']}...")
        print()


def run_fun_queries():
    """Run a series of interesting queries."""
    queries = [
        "How can we solve climate change?",
        "What are the latest advances in artificial intelligence?",
        "Tell me about space exploration and Mars",
        "What is quantum computing and how does it work?",
        "How do brain-computer interfaces work?",
        "What are the ethical concerns with gene editing?",
        "How is renewable energy changing the world?",
    ]
    
    index = pc.Index(INDEX_NAME)
    
    print(" Running Fun Queries on Article Embeddings!\n")
    print("="*80)
    
    for query in queries:
        query_embedding = get_embedding(query)
        results = index.query(
            vector=query_embedding,
            top_k=TOP_K,
            include_metadata=True
        )
        display_results(query, results)
        print("\n" + "-"*80 + "\n")


def interactive_query():
    """Interactive mode for custom queries."""
    print("Interactive Article Search")
    print("Type your query (or 'exit' to quit):\n")
    
    while True:
        query_text = input("Query: ").strip()
        
        if query_text.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
        
        if not query_text:
            continue
        
        try:
            results = query_articles(query_text, top_k=TOP_K)
            display_results(query_text, results)
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Run predefined fun queries
        if sys.argv[1] == "--fun":
            run_fun_queries()
        else:
            # Query with provided text
            query_text = " ".join(sys.argv[1:])
            results = query_articles(query_text)
            display_results(query_text, results)
    else:
        # Interactive mode
        interactive_query()

