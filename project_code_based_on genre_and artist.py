import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv('Music Info.csv')
df = df[['name','artist','tags','year','track_id']]

df = df.replace('', pd.NA)
df = df.dropna(subset=['tags'])

# Remove commas from 'tags' → make them space-separated
df['tags'] = df['tags'].str.replace(',', ' ', regex=False)

df['combined'] = df['artist'] + " " + df['tags'].str.replace(',', ' ', regex=False)
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['combined'])


df['year'] = pd.to_numeric(df['year'], errors='coerce')
# Scale year using MinMaxScaler
scaler = MinMaxScaler()
df['year_scaled'] = scaler.fit_transform(df[['year']])

# cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
def find_similar_songs_combined(song_name, top_n=10, alpha=0.6):
    if song_name not in df['name'].values:
        return f"Song '{song_name}' not found in dataset."
    
    idx = df[df['name'] == song_name].index[0]
    
    # 1️⃣ Tag + Artist similarity
    query_vector = tfidf_matrix[idx]
    tags_artist_sim = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    # 2️⃣ Year similarity (cosine of scaled year)
    year_vector = df['year_scaled'].values.reshape(-1, 1)
    query_year = year_vector[idx].reshape(1, -1)
    year_sim = cosine_similarity(query_year, year_vector).flatten()
    
    # 3️⃣ Combine similarities: weighted sum
    final_sim = alpha * tags_artist_sim + (1 - alpha) * year_sim
    
    # Exclude the song itself
    sim_scores = [(i, score) for i, score in enumerate(final_sim) if i != idx]
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Return top N similar songs
    top_songs = [(df.iloc[i]['name'], score) for i, score in sim_scores[:top_n]]
    return top_songs


print(find_similar_songs_combined('The Levy'))