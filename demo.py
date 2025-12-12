"""
Quick demo script showing how to use the vector database.
This script demonstrates inserting embeddings and running queries.
"""
import os
from dotenv import load_dotenv
from insert_embeddings import insert_embeddings
from query_embeddings import query_articles, display_results

load_dotenv()


def main():
    """Run a complete demo."""
    print("="*80)
    print(" Vector Database Demo with Pinecone")
    print("="*80)
    
    # Check if API keys are set
    if not os.getenv("PINECONE_API_KEY") or not os.getenv("OPENAI_API_KEY"):
        print("\n Error: Please set PINECONE_API_KEY and OPENAI_API_KEY in your .env file")
        return
    
    print("\n Step 1: Inserting article embeddings...")
    print("-"*80)
    try:
        insert_embeddings()
    except Exception as e:
        print(f"Error inserting embeddings: {e}")
        return
    
    print("\n" + "="*80)
    print(" Step 2: Running sample queries...")
    print("="*80)
    
    # Run some fun queries
    sample_queries = [
        "How can artificial intelligence help solve climate change?",
        "What are the latest discoveries in space exploration?",
        "Tell me about quantum computing applications",
    ]
    
    for query in sample_queries:
        try:
            results = query_articles(query, top_k=2)
            display_results(query, results)
        except Exception as e:
            print(f"Error querying: {e}")
    
    print("\n Demo complete! Try running 'python query_embeddings.py' for interactive mode.")


if __name__ == "__main__":
    main()

