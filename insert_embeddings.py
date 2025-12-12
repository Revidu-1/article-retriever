"""
Script to insert article embeddings into Pinecone vector database.
"""
import os
import json
import time
from typing import List, Dict
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from openai import OpenAI
from tqdm import tqdm

# Load environment variables
load_dotenv()

# Initialize clients
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Configuration
INDEX_NAME = "article-embeddings"
DIMENSION = 1536  # OpenAI text-embedding-ada-002 dimension
METRIC = "cosine"


def create_index_if_not_exists():
    """Create Pinecone index if it doesn't exist."""
    existing_indexes = [index.name for index in pc.list_indexes()]
    
    if INDEX_NAME not in existing_indexes:
        print(f"Creating index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index '{INDEX_NAME}' created successfully!")
        print("Waiting for index to be ready...")
        time.sleep(5)  # Wait for index to be ready
    else:
        print(f"Index '{INDEX_NAME}' already exists.")


def get_embedding(text: str) -> List[float]:
    """Generate embedding for text using OpenAI."""
    response = openai_client.embeddings.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response.data[0].embedding


def load_articles(file_path: str = "articles.json") -> List[Dict]:
    """Load articles from JSON file."""
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def insert_embeddings():
    """Main function to insert embeddings into Pinecone."""
    # Create index if needed
    create_index_if_not_exists()
    
    # Connect to index
    index = pc.Index(INDEX_NAME)
    
    # Load articles
    print("Loading articles...")
    articles = load_articles()
    print(f"Loaded {len(articles)} articles.")
    
    # Prepare vectors for batch insertion
    vectors_to_upsert = []
    
    print("Generating embeddings and preparing vectors...")
    for i, article in enumerate(tqdm(articles, desc="Processing articles")):
        # Create embedding for article content
        embedding = get_embedding(article["content"])
        
        # Prepare metadata
        metadata = {
            "title": article["title"],
            "author": article["author"],
            "category": article["category"],
            "content": article["content"][:500]  # Store first 500 chars for preview
        }
        
        # Create vector object
        vector = {
            "id": f"article_{i}",
            "values": embedding,
            "metadata": metadata
        }
        
        vectors_to_upsert.append(vector)
    
    # Batch upsert vectors
    print(f"\nInserting {len(vectors_to_upsert)} vectors into Pinecone...")
    batch_size = 100
    
    for i in tqdm(range(0, len(vectors_to_upsert), batch_size), desc="Uploading batches"):
        batch = vectors_to_upsert[i:i + batch_size]
        index.upsert(vectors=batch)
    
    print(f"\n Successfully inserted {len(vectors_to_upsert)} article embeddings!")
    print(f"Index stats: {index.describe_index_stats()}")


if __name__ == "__main__":
    insert_embeddings()

