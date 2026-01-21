import streamlit as st
import pandas as pd
import pickle
import requests

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="CineMatch", layout="wide", page_icon="🍿")

# --- SESSION STATE INITIALIZATION ---
if 'page_selection' not in st.session_state:
    st.session_state['page_selection'] = 'Home'

# --- CUSTOM CSS ---
st.markdown("""
<style>
    /* 1. Main Background (Black) */
    .stApp {
        background-color: #000000;
        color: white;
    }
    
    /* 2. Header Fix */
    header[data-testid="stHeader"] {
        background-color: #000000 !important;
    }
    
    /* 3. Sidebar Style */
    section[data-testid="stSidebar"] {
        background-color: #F5C518;
    }
    
    /* A. Force General Sidebar Text to be Black */
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] div,
    section[data-testid="stSidebar"] label {
        color: #000000 !important;
    }

    /* B. BUTTON TEXT OVERRIDE (THE FIX) */
    /* This forces the text inside the button to be YELLOW, overriding the rule above */
    section[data-testid="stSidebar"] button[kind="primary"] * {
        color: #F5C518 !important;
    }

    /* 4. Search Box Fixes */
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #000000 !important;
        border: 2px solid #000000;
    }
    input[aria-autocomplete="list"] {
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
        caret-color: #000000 !important;
    }
    div[data-baseweb="select"] span {
        color: #000000 !important;
    }
    div[data-baseweb="popover"] div {
        background-color: #ffffff !important;
        color: #000000 !important;
    }
    
    /* 5. Buttons Styling */
    button[kind="primary"] {
        background-color: #000000 !important;
        border: 2px solid #000000;
        font-weight: bold !important;
        transition: 0.3s;
    }
    button[kind="primary"]:hover {
        background-color: #333333 !important;
        transform: scale(1.02);
    }
    
    /* 6. Cards */
    .feature-card {
        background-color: #1a1a1a;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #F5C518;
        margin-bottom: 20px;
        height: 200px; 
    }
    .feature-card h3 {
        color: #F5C518 !important;
        margin-top: 0;
    }
    .feature-card p {
        color: #cccccc !important;
        font-size: 16px;
    }
    
    /* 7. ABOUT ME SECTION STYLE */
    .about-section {
        background-color: #111111;
        border: 1px solid #333;
        border-radius: 15px;
        padding: 40px;
        margin-top: 50px;
        text-align: left;
    }
    .about-header {
        color: #F5C518;
        font-family: 'Arial Black';
        font-size: 30px;
        margin-bottom: 20px;
    }
    .about-text {
        color: #dddddd;
        font-size: 18px;
        line-height: 1.6;
        margin-bottom: 20px;
    }
    
    /* 8. Movie Image & Text Styles */
    .movie-img {
        width: 100%;
        height: 350px !important;
        object-fit: cover !important;
        border-radius: 12px;
        box-shadow: 0 4px 8px rgba(245, 197, 24, 0.2);
    }
    .movie-title {
        font-family: 'Arial Black', sans-serif;
        font-size: 50px !important;
        color: #F5C518;
        margin-bottom: 0px;
    }
    .movie-meta {
        font-size: 20px !important; 
        color: #dddddd;
        margin-bottom: 15px;
    }
    .match-score {
        background-color: #F5C518;
        color: black;
        padding: 5px 10px;
        border-radius: 5px;
        font-weight: 900;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# --- API KEY ---
try:
    API_KEY = st.secrets["omdb_api_key"] 
except:
    st.error("⚠️ API Key missing! Check your secrets.toml file.")
    st.stop()

# --- LOAD DATA ---
@st.cache_data
def load_data():
    movies_dict = pickle.load(open('movie_dict.pkl','rb'))
    movies = pd.DataFrame(movies_dict)
    
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vectors = cv.fit_transform(movies['tags']).toarray()
    similarity = cosine_similarity(vectors)
    return movies, similarity

movies, similarity = load_data()

# --- HELPER FUNCTIONS ---
def fetch_movie_details(movie_title):
    try:
        url = f"http://www.omdbapi.com/?t={movie_title}&apikey={API_KEY}"
        data = requests.get(url).json()
        return {
            "poster": data.get('Poster', "https://via.placeholder.com/500x750?text=No+Image"),
            "year": data.get('Year', "N/A"),
            "rating": data.get('imdbRating', "N/A"),
            "plot": data.get('Plot', "No details available."),
            "director": data.get('Director', "N/A"),
            "actors": data.get('Actors', "N/A"),
            "genre": data.get('Genre', "N/A"),
            "trailer": f"https://www.youtube.com/results?search_query={movie_title}+trailer"
        }
    except:
        return None

def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    
    recommendations = []
    for i in movies_list:
        title = movies.iloc[i[0]].title
        score = round(i[1] * 100)
        details = fetch_movie_details(title)
        if details:
            details['title'] = title
            details['match_score'] = score
            recommendations.append(details)
    return recommendations

# ================= NAVIGATION LOGIC =================
def go_to_recommender():
    st.session_state['page_selection'] = 'Recommender'

with st.sidebar:
    st.markdown("## ⚡ **MENU**")
    page = st.radio(
        "", 
        ["Home", "Recommender"], 
        key='page_selection',
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.caption("**Developed by Jay Pandya**")

# ================= PAGE 1: HOME =================
if page == "Home":
    # Hero Section
    hero_col1, hero_col2 = st.columns([1.5, 1], gap="large")
    with hero_col1:
        st.image("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?w=800&auto=format&fit=crop&q=60&ixlib=rb-4.0.3", use_container_width=True)
    with hero_col2:
        st.markdown("<h1 style='color: #F5C518; font-size: 50px; font-family: Arial Black; margin-bottom: 0px; white-space: nowrap;'>CINEMATCH</h1>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: white; margin-top: -10px;'>UNCOVER THE NARRATIVE DNA OF CINEMA</h3>", unsafe_allow_html=True)
        st.write("")
        st.markdown("""
        <div style='font-size: 18px; color: #cccccc;'>
        Algorithms shouldn't just match keywords they should understand the soul of a film. CineMatch digs past the blockbuster surface to find movies that share the same heartbeat, visual style, and thematic depth as your favorites.
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.button("🚀 LAUNCH RECOMMENDER ENGINE", type="primary", use_container_width=True, on_click=go_to_recommender)

    st.write("")
    st.divider()
    st.write("")
    
    # Features
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="feature-card"><h3>🌍 The Living Archive</h3><p>Connecting you directly to the global film database, fetching pristine posters, cast lists, and metadata in real-time.</p></div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<div class="feature-card"><h3>📊 Live OMDb Data</h3><p>Fetches real-time movie posters, IMDb ratings, director info, and cast details directly from the cloud.</p></div>', unsafe_allow_html=True)
    with col3:
        st.markdown('<div class="feature-card"><h3>🎯 Smart Match Scores</h3><p>Every recommendation comes with a precision percentage score, so you know exactly how close the match is.</p></div>', unsafe_allow_html=True)

   # --- NEW SECTION: ABOUT THE DEVELOPER ---
    st.markdown("""
<div class="about-section">
<h2 class="about-header">🎞️ About CineMatch</h2>

<p class="about-text">
    Hi, I'm <b>Jay Pandya</b>. As a Data Science student and a dedicated <b>Cinephile</b>, I realized that modern streaming algorithms are designed for <i>engagement</i>, not <i>art</i>. They often trap us in a "filter bubble" of the same 5 blockbusters.
</p>
<p class="about-text">
    I built <b>CineMatch</b> to break that bubble. Instead of just looking at what you <i>bought</i>, this AI analyzes the <b>narrative DNA</b> of the movie—the plot vectors, the director's unique style, and the cast's chemistry—to find mathematical connections between films that you might have otherwise missed.
</p>

<hr style="border-color: #333;">

<h3 style="color: #F5C518;">📚 Dataset & Limitations</h3>
<p class="about-text">
    This engine is trained on the <b>TMDB 5000 Movies Dataset</b>, a comprehensive archive of global cinema. Please note:
</p>
<ul style="color: #cccccc; font-size: 18px;">
    <li>✅ <b>Includes:</b> A massive library of international hits, cult classics, and hidden gems up to 2017.</li>
    <li>❌ <b>Excludes:</b> Very recent releases and some hyper-regional niche cinema.</li>
</ul>
</div>
""", unsafe_allow_html=True)

# ================= PAGE 2: RECOMMENDER =================
elif page == "Recommender":
    with st.sidebar:
        st.markdown("### 🎬 **Search Library**")
        selected_movie_name = st.selectbox("Select a movie:", movies['title'].values)
        current_movie = fetch_movie_details(selected_movie_name)
        st.write("")
        if st.button('GENERATE MATCHES', type="primary"):
            st.session_state['show_recommendations'] = True
        if 'show_recommendations' not in st.session_state:
            st.session_state['show_recommendations'] = False

    if current_movie:
        col_poster, col_info = st.columns([1, 2.5])
        with col_poster:
            st.markdown(f'<img src="{current_movie["poster"]}" class="movie-img">', unsafe_allow_html=True)
        with col_info:
            st.markdown(f"<p class='movie-title'>{selected_movie_name}</p>", unsafe_allow_html=True)
            st.markdown(f"<p class='movie-meta'>📅 {current_movie['year']}   |   ⭐ {current_movie['rating']}/10</p>", unsafe_allow_html=True)
            genres = current_movie['genre'].split(",")
            genre_html = "".join([f"<span style='background:#F5C518; color:black; padding:5px 10px; border-radius:4px; margin-right:5px; font-weight:bold;'>{g.strip()}</span>" for g in genres])
            st.markdown(genre_html, unsafe_allow_html=True)
            st.write("")
            st.markdown(f"### *{current_movie['plot']}*")
            st.markdown(f"**🎬 Director:** {current_movie['director']}")
            st.markdown(f"**🎭 Cast:** {current_movie['actors']}")
            st.write("")
            st.link_button("▶ WATCH TRAILER", current_movie['trailer'], type="primary")

    st.divider()

    if st.session_state['show_recommendations']:
        st.markdown("<h2 style='color: #F5C518;'>Top Recommendations</h2>", unsafe_allow_html=True)
        results = recommend(selected_movie_name)
        cols = st.columns(5)
        for idx, movie in enumerate(results):
            with cols[idx]:
                st.markdown(f'<img src="{movie["poster"]}" class="movie-img">', unsafe_allow_html=True)
                st.markdown(f"<div class='match-score'>⚡ {movie['match_score']}% Match</div>", unsafe_allow_html=True)
                st.markdown(f"**{movie['title']}**")
                st.caption(f"{movie['year']} • ⭐ {movie['rating']}")
                first_genre = movie['genre'].split(",")[0]
                st.markdown(f"<span style='font-size:12px; color:#888;'>{first_genre}</span>", unsafe_allow_html=True)
                st.write("")
                st.link_button("🎥 Trailer", movie['trailer'])