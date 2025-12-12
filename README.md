# Vector Database with Pinecone - Article Embeddings

A simple vector database project using Pinecone to store and query article embeddings. This project demonstrates semantic search capabilities by embedding articles and finding similar content based on meaning rather than exact keyword matches.

## 🎯 Features

- **Article Embeddings**: Convert articles into vector embeddings using OpenAI's `text-embedding-ada-002` model
- **Pinecone Integration**: Store embeddings in Pinecone's managed vector database
- **Semantic Search**: Query articles by meaning, not just keywords
- **Fun Queries**: Pre-built interesting queries to explore the database
- **Interactive Mode**: Custom query interface for exploring the embeddings

## 📋 Prerequisites

- Python 3.8+
- Pinecone account (free tier available at [pinecone.io](https://www.pinecone.io))
- OpenAI API key (get one at [platform.openai.com](https://platform.openai.com))

## 🚀 Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd embeddings
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   
   Create a `.env` file in the root directory:
   ```env
   PINECONE_API_KEY=your_pinecone_api_key_here
   OPENAI_API_KEY=your_openai_api_key_here
   ```

   **Note**: Get your Pinecone API key from [app.pinecone.io](https://app.pinecone.io) and your OpenAI API key from [platform.openai.com](https://platform.openai.com).

4. **Insert embeddings into Pinecone**
   ```bash
   python insert_embeddings.py
   ```
   
   This will:
   - Create a Pinecone index (if it doesn't exist)
   - Load articles from `articles.json`
   - Generate embeddings for each article
   - Upload them to Pinecone

## 🔍 Usage

### Run Predefined Fun Queries

```bash
python query_embeddings.py --fun
```

This runs a series of interesting queries like:
- "How can we solve climate change?"
- "What are the latest advances in artificial intelligence?"
- "Tell me about space exploration and Mars"
- And more!

### Query with Custom Text

```bash
python query_embeddings.py "What is quantum computing?"
```

### Interactive Mode

```bash
python query_embeddings.py
```

Then type your queries interactively. Type `exit` or `quit` to leave.

## 📊 Sample Articles

The project includes 10 diverse articles covering:
- Artificial Intelligence
- Quantum Computing
- Space Exploration
- Renewable Energy
- Neural Interfaces
- Deep Sea Exploration
- Cryptocurrency & Blockchain
- Gene Editing (CRISPR)
- Virtual & Augmented Reality
- Climate Change Solutions

## 🎬 Demo Video

**Note**: A Loom video (2-3 minutes) should be created to demonstrate:
1. Setting up the project
2. Inserting embeddings
3. Running fun queries
4. Showing semantic search results

## 🏗️ Project Structure

```
embeddings/
├── articles.json           # Sample articles data
├── insert_embeddings.py    # Script to insert embeddings
├── query_embeddings.py    # Script to query the database
├── requirements.txt       # Python dependencies
├── .gitignore            # Git ignore file
└── README.md             # This file
```

## 🔧 How It Works

1. **Embedding Generation**: Articles are converted to 1536-dimensional vectors using OpenAI's embedding model
2. **Vector Storage**: Embeddings are stored in Pinecone with metadata (title, author, category, content preview)
3. **Semantic Search**: Queries are also converted to embeddings, then Pinecone finds the closest matching articles using cosine similarity
4. **Results**: Returns top-k most similar articles with similarity scores

## 💡 Example Queries

Try these queries to see semantic search in action:

- "Tell me about AI and machine learning"
- "What are scientists discovering in the ocean?"
- "How can technology help the environment?"
- "What's new in biotechnology?"
- "Explain virtual reality applications"

## 📝 Notes

- The index name is `article-embeddings` (can be changed in the scripts)
- Uses Pinecone's serverless index on AWS (us-east-1)
- Embeddings use cosine similarity metric
- Each article is stored with metadata for easy retrieval

## 🐛 Troubleshooting

- **API Key Errors**: Make sure your `.env` file has correct API keys
- **Index Not Found**: Run `insert_embeddings.py` first to create the index
- **Rate Limits**: OpenAI and Pinecone have rate limits on free tiers

## 📄 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- [Pinecone](https://www.pinecone.io) for the vector database
- [OpenAI](https://openai.com) for the embedding model

