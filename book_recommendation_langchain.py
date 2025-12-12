import pandas as pd
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List

# Initialize OpenAI components
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    openai_api_key=os.getenv("OPENAI_API_KEY")
)

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    openai_api_key=os.getenv("OPENAI_API_KEY")
)


def load_books_data(csv_path: str = "books.csv") -> pd.DataFrame:
    """
    Load and prepare the books dataset
    Following video timestamp: 16:59-34:36
    """
    print("📚 Loading books dataset...")
    
    # Load the CSV file
    df = pd.read_csv(csv_path)
    
    # Clean the data
    df = df.dropna(subset=['title', 'description'])
    df['description'] = df['description'].str.strip()
    df['categories'] = df['categories'].fillna('Unknown')
    
    # Remove books with very short descriptions
    df = df[df['description'].str.len() > 50]
    
    print(f"✅ Loaded {len(df)} books with descriptions")
    
    return df


def create_vector_database(df: pd.DataFrame, save_path: str = "books_vectordb"):
    """
    Create FAISS vector database from book descriptions
    Following video timestamp: 58:46-1:05:50
    """
    print("\n🔧 Creating vector database...")
    
    # Prepare documents for embedding
    documents = []
    for idx, row in df.iterrows():
        # Combine relevant text fields for better semantic search
        content = f"""
        Title: {row['title']}
        Authors: {row['authors']}
        Categories: {row['categories']}
        Description: {row['description']}
        Rating: {row.get('average_rating', 'N/A')}
        """
        
        # Create Document object with metadata
        doc = Document(
            page_content=content,
            metadata={
                'title': row['title'],
                'authors': row['authors'],
                'categories': row['categories'],
                'description': row['description'],
                'thumbnail': row.get('thumbnail', ''),
                'isbn': row.get('isbn13', ''),
                'rating': row.get('average_rating', 0),
                'index': idx
            }
        )
        documents.append(doc)
    
    print(f"📄 Created {len(documents)} documents")
    
    # Create FAISS vector store
    print("🚀 Building FAISS index (this may take a moment)...")
    vectordb = FAISS.from_documents(documents, embeddings)
    
    # Save the vector database
    vectordb.save_local(save_path)
    print(f"💾 Vector database saved to {save_path}")
    
    return vectordb


def load_vector_database(load_path: str = "books_vectordb"):
    """
    Load existing FAISS vector database
    """
    print(f"\n📂 Loading vector database from {load_path}...")
    vectordb = FAISS.load_local(
        load_path, 
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("✅ Vector database loaded")
    return vectordb


def semantic_search(vectordb, query: str, k: int = 5) -> List[Document]:
    """
    Perform semantic similarity search
    Following video timestamp: 58:46-1:05:50
    """
    print(f"\n🔍 Searching for: '{query}'")
    
    # Use similarity search with scores
    results_with_scores = vectordb.similarity_search_with_score(query, k=k)
    
    # Extract documents
    results = [doc for doc, score in results_with_scores]
    
    print(f"✅ Found {len(results)} similar books")
    
    return results


def generate_recommendations(query: str, similar_books: List[Document]) -> str:
    """
    Use LLM to generate personalized recommendations
    Following video timestamp: 1:22:21-1:26:24
    """
    print("\n🤖 Generating personalized recommendations...")
    
    # Prepare context from similar books
    books_context = "\n\n".join([
        f"Book {i+1}:\n"
        f"Title: {doc.metadata['title']}\n"
        f"Authors: {doc.metadata['authors']}\n"
        f"Categories: {doc.metadata['categories']}\n"
        f"Description: {doc.metadata['description'][:300]}...\n"
        f"Rating: {doc.metadata['rating']}"
        for i, doc in enumerate(similar_books)
    ])
    
    # Create prompt for LLM
    prompt = f"""You are an expert book recommendation assistant. Based on the user's query and the most similar books found, provide personalized book recommendations.

User's Query: "{query}"

Similar Books Found:
{books_context}

Please provide:
1. A brief analysis of what the user is looking for
2. Detailed recommendations for the top 3 books that best match their interests
3. Explain why each book is a good fit
4. Suggest which book to start with

Be enthusiastic, helpful, and specific in your recommendations!
"""
    
    # Get LLM response
    response = llm.invoke(prompt)
    
    return response.content


def recommend_books(vectordb, query: str, k: int = 5):
    """
    Main recommendation function
    Combines semantic search with LLM enhancement
    """
    print("\n" + "="*80)
    print("📚 BOOK RECOMMENDATION SYSTEM")
    print("="*80)
    
    # Step 1: Semantic search
    similar_books = semantic_search(vectordb, query, k=k)
    
    # Step 2: Display found books
    print("\n📖 Top Similar Books:")
    print("-" * 80)
    for i, doc in enumerate(similar_books, 1):
        print(f"\n{i}. {doc.metadata['title']}")
        print(f"   Authors: {doc.metadata['authors']}")
        print(f"   Categories: {doc.metadata['categories']}")
        print(f"   Rating: {doc.metadata['rating']}")
        print(f"   Description: {doc.metadata['description'][:150]}...")
    
    # Step 3: Generate LLM recommendations
    print("\n" + "-" * 80)
    recommendations = generate_recommendations(query, similar_books)
    
    print("\n💡 PERSONALIZED RECOMMENDATIONS:")
    print("="*80)
    print(recommendations)
    print("="*80)
    
    return recommendations


def main():
    """
    Main execution function
    """
    print("="*80)
    print("🚀 SEMANTIC BOOK RECOMMENDATION SYSTEM")
    print("="*80)
    
    # Check for API key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ ERROR: Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY='your-api-key-here'")
        return
    
    # Check if books.csv exists
    if not os.path.exists("books.csv"):
        print("\n❌ ERROR: books.csv not found in current directory")
        print("Please ensure books.csv is in the same directory as this script")
        return
    
    # Load or create vector database
    try:
        # Try to load existing database
        vectordb = load_vector_database("books_vectordb")
    except Exception as e:
        print(f"\n⚠️  Could not load existing database: {e}")
        print("Creating new vector database...")
        
        # Load data and create new database
        df = load_books_data("books.csv")
        vectordb = create_vector_database(df, "books_vectordb")
    
    # Example queries
    print("\n\n🎯 RUNNING EXAMPLE RECOMMENDATIONS:")
    print("="*80)
    
    example_queries = [
        "fantasy books with magic and adventure",
        "science fiction about space exploration",
        "historical fiction set during World War II"
    ]
    
    for query in example_queries:
        recommend_books(vectordb, query, k=5)
        print("\n\n")
    
    # Interactive mode
    print("\n" + "="*80)
    print("💬 INTERACTIVE MODE - Try your own queries!")
    print("="*80)
    print("Type 'quit' to exit\n")
    
    while True:
        user_query = input("What kind of books are you looking for? ").strip()
        
        if user_query.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thank you for using the Book Recommendation System!")
            break
        
        if user_query:
            recommend_books(vectordb, user_query, k=5)
            print("\n")


if __name__ == "__main__":
    main()