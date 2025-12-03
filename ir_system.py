#Phase 1: Data Loading and Preprocessing
import pandas as pd
import re
import uuid
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

#  section to limit how wide the output can be:
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 100) # Sets the maximum width of the terminal display to 100 characters

# --- Configuration ---
FILE_PATH = 'Articles.csv'
TEXT_COLUMN = 'Article'  # **CRITICAL: Change this to the column name holding the article content**
TOP_N_RESULTS = 10
# ---

# --- TREC OUTPUT CONFIGURATION ---
OUTPUT_RUN_FILE = 'my_results.txt' # The name of the output file
TOP_K = 1000                    # Maximum documents to report per query (standard TREC cutoff)
# ---

# Initialize tools
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Cleans, tokenizes, removes stop words, and lemmatizes the text."""
    if not isinstance(text, str):
        return "" # Handle non-string values gracefully

    # 1. Case Folding and Punctuation Removal
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    
    # 2. Tokenization and Cleaning
    words = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
            
    return " ".join(words)

# Load the data
try:
    # Use the appropriate encoding that worked for your file (e.g., 'cp1252' or 'latin1')
    df = pd.read_csv(FILE_PATH, encoding='Windows-1252')
    print(f"Loaded {len(df)} documents.")
    
    # Create the processed column
    df['processed_text'] = df[TEXT_COLUMN].apply(preprocess_text)
    
except FileNotFoundError:
    print(f"Error: File not found at {FILE_PATH}. Check your file path.")
    exit()
except Exception as e:
    print(f"An error occurred during loading: {e}")
    exit()

#Phase 2 - INDEXING
# Initialize the TF-IDF Vectorizer
# max_features controls the size of the vocabulary (index)
vectorizer = TfidfVectorizer(max_features=20000) 

# Fit the vectorizer to the processed text and transform the corpus
# This creates the Term-Document Matrix (our 'index')
tfidf_matrix = vectorizer.fit_transform(df['processed_text'])

print(f"Index created. Total unique terms: {len(vectorizer.vocabulary_)}")
print(f"Term-Document Matrix shape: {tfidf_matrix.shape}")

#Phase 3 - Retrieve and Rank
def retrieve_documents(query, query_id, top_n=TOP_N_RESULTS):
    """
    Processes a query, calculates similarity, and returns the top N ranked documents.
    """
    # 1. Preprocess the Query
    processed_query = preprocess_text(query)
    if not processed_query:
        print("Query is too short or contains only stop words.")
        return []

    # 2. Vectorize the Query
    # Must use the fitted 'vectorizer.transform()' (NOT fit_transform)
    query_vector = vectorizer.transform([processed_query])
    
    # 3. Calculate Cosine Similarity
    # Compares the query vector against ALL document vectors
    cosine_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    # 4. Rank and Retrieve Top N Documents
    # Get the indices of the documents sorted by score (descending)
    ranked_indices = cosine_scores.argsort()[::-1]
    
    # Filter for documents that have a similarity score > 0
    top_indices = [
        i for i in ranked_indices if cosine_scores[i] > 0.001
    ][:top_n]
    
    # 5. Compile Results
    results = []
    for rank, idx in enumerate(top_indices):
        results.append({
            'Rank': rank + 1,
            'Score': cosine_scores[idx],
            'Doc_Id': df.iloc[idx][TEXT_COLUMN],
            'Query_Id': query_id,
            'Original Text Snippet': df.iloc[idx][TEXT_COLUMN][:150] + "..."
        })
        
    return results

# Phase 4 - User query

def main():
    """Runs the main IR system loop."""
    print("\n--- Information Retrieval System Initialized ---")
    print("Enter a query to search, or type 'quit' to exit.")

    while True:
        user_query = input("\nEnter Search Query: ").strip()
        qid = uuid.uuid4
        if user_query.lower() == 'quit':
            print("System shut down. Goodbye!")
            break
        
        if not user_query:
            continue

        results = retrieve_documents(user_query,  qid, TOP_N_RESULTS)
        
        if not results:
            print(f"No relevant documents found for '{user_query}'.")
        else:
            print(f"\n Found {len(results)} relevant documents:")
            for result in results:
                print(f"--------------------------------------------------")
                print(f"RANK {result['Rank']} (Score: {result['Score']:.4f})")
                print(f"Snippet: {result['Original Text Snippet']}")
            print("--------------------------------------------------")

if __name__ == "__main__":
    main()