
import pandas as pd
import re
import uuid
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 100) 

FILE_PATH = 'Articles.csv'
TEXT_COLUMN = 'Article' 
TOP_N_RESULTS = 10


stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):
    """Cleans, tokenizes, removes stop words, and lemmatizes the text."""
    if not isinstance(text, str):
        return "" 
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    
    
    words = [
        lemmatizer.lemmatize(word)
        for word in text.split()
        if word not in stop_words and len(word) > 1
    ]
            
    return " ".join(words)


try:
    
    df = pd.read_csv(FILE_PATH, encoding='Windows-1252')
    print(f"Loaded {len(df)} documents.")
    df['processed_text'] = df[TEXT_COLUMN].apply(preprocess_text)
    
except FileNotFoundError:
    print(f"Error: File not found at {FILE_PATH}. Check your file path.")
    exit()
except Exception as e:
    print(f"An error occurred during loading: {e}")
    exit()

vectorizer = TfidfVectorizer(max_features=20000) 
tfidf_matrix = vectorizer.fit_transform(df['processed_text'])

print(f"Index created. Total unique terms: {len(vectorizer.vocabulary_)}")
print(f"Term-Document Matrix shape: {tfidf_matrix.shape}")


def retrieve_documents(query, query_id, top_n=TOP_N_RESULTS):
    
    processed_query = preprocess_text(query)
    if not processed_query:
        print("Query is too short or contains only stop words.")
        return []

    
    query_vector = vectorizer.transform([processed_query])
    cosine_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    ranked_indices = cosine_scores.argsort()[::-1]
    
    
    top_indices = [
        i for i in ranked_indices if cosine_scores[i] > 0.001
    ][:top_n]
    
    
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


def main():
    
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