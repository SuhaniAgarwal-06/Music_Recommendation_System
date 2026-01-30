import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# -------------------- LOAD DATA --------------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/spotify_tracks.csv")
    # sample to avoid memory issues
    df = df.sample(1000, random_state=42).reset_index(drop=True)
    return df

df = load_data()

# -------------------- FEATURE ENGINEERING --------------------
features = df[['danceability', 'energy', 'valence', 'tempo', 'loudness']]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

similarity_matrix = cosine_similarity(scaled_features)

# -------------------- RECOMMENDATION FUNCTIONS --------------------
def recommend_songs(song_index, n=5):
    similarity_scores = list(enumerate(similarity_matrix[song_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    top_songs = similarity_scores[1:n+1]
    return df.iloc[[i[0] for i in top_songs]]

def recommend_by_song_name(song_name, n=5):
    matches = df[df['track_name'].str.contains(song_name, case=False, na=False)]
    if matches.empty:
        return None
    song_index = matches.index[0]
    return recommend_songs(song_index, n)

def recommend_by_mood(mood, n=5):
    if mood == "Happy 😊":
        filtered = df[(df['valence'] > 0.6) & (df['energy'] > 0.5)]
    elif mood == "Sad 😔":
        filtered = df[(df['valence'] < 0.4) & (df['energy'] < 0.5)]
    elif mood == "Energetic 🔥":
        filtered = df[df['energy'] > 0.7]
    elif mood == "Calm 😌":
        filtered = df[df['energy'] < 0.4]
    else:
        return None

    return filtered.sample(min(n, len(filtered)))

def recommend_by_language(language, n=5):
    filtered = df[df['language'].str.contains(language, case=False, na=False)]
    if filtered.empty:
        return None
    return filtered.sample(min(n, len(filtered)))

# -------------------- STREAMLIT UI --------------------
st.set_page_config(page_title="Music Recommendation System", layout="wide")

st.title("🎵 Spotify-Style Music Recommendation System")
st.write("Discover music by song, mood, or language using audio-feature similarity.")

st.sidebar.title("🎧 Discover Music")
option = st.sidebar.radio(
    "Choose recommendation type:",
    ["Search by Song", "Search by Mood", "Search by Language"]
)

num_recs = st.sidebar.slider("Number of recommendations", 1, 10, 5)

# -------------------- SEARCH BY SONG --------------------
if option == "Search by Song":
    song_input = st.text_input("Enter a song name")

    if st.button("Recommend"):
        if song_input.strip() == "":
            st.warning("Please enter a song name.")
        else:
            results = recommend_by_song_name(song_input, num_recs)
            if results is None:
                st.error("Song not found. Try another name.")
            else:
                st.subheader("🎧 Recommended Songs")
                st.dataframe(
                    results[['track_name', 'artist_name', 'energy', 'valence']]
                )

# -------------------- SEARCH BY MOOD --------------------
elif option == "Search by Mood":
    mood = st.selectbox(
        "Select your mood",
        ["Happy 😊", "Sad 😔", "Energetic 🔥", "Calm 😌"]
    )

    if st.button("Recommend"):
        results = recommend_by_mood(mood, num_recs)
        st.subheader(f"🎭 {mood} Songs")
        st.dataframe(
            results[['track_name', 'artist_name', 'energy', 'valence']]
        )

# -------------------- SEARCH BY LANGUAGE --------------------
elif option == "Search by Language":
    language = st.text_input("Enter language (e.g. hindi, english)")

    if st.button("Recommend"):
        results = recommend_by_language(language, num_recs)
        if results is None:
            st.error("Language not found.")
        else:
            st.subheader(f"🌍 {language.title()} Songs")
            st.dataframe(
                results[['track_name', 'artist_name', 'language']]
            )
