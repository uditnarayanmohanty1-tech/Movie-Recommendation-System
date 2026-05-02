import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── Built-in Movie Dataset ────────────────────────────────────
movies_data = [
    # ACTION & SUPERHERO
    {"title": "The Dark Knight", "genres": "Action Crime Drama", "tags": "batman joker gotham superhero villain crime action thriller"},
    {"title": "The Dark Knight Rises", "genres": "Action Crime Drama", "tags": "batman bane gotham superhero action thriller"},
    {"title": "Batman Begins", "genres": "Action Crime Drama", "tags": "batman origin gotham superhero action"},
    {"title": "Inception", "genres": "Action Sci-Fi", "tags": "dream reality mind heist scifi thriller action"},
    {"title": "Interstellar", "genres": "Adventure Sci-Fi", "tags": "space time wormhole black hole nasa scifi adventure"},
    {"title": "The Matrix", "genres": "Action Sci-Fi", "tags": "simulation reality hacker virtual world action scifi"},
    {"title": "The Matrix Reloaded", "genres": "Action Sci-Fi", "tags": "simulation reality neo agent action scifi"},
    {"title": "Avengers Endgame", "genres": "Action Adventure", "tags": "superhero marvel avengers thanos time travel action"},
    {"title": "Avengers Infinity War", "genres": "Action Adventure", "tags": "superhero marvel thanos infinity stones action"},
    {"title": "Iron Man", "genres": "Action Sci-Fi", "tags": "tony stark superhero suit technology marvel action"},
    {"title": "Iron Man 2", "genres": "Action Sci-Fi", "tags": "tony stark whiplash technology marvel action"},
    {"title": "Iron Man 3", "genres": "Action Sci-Fi", "tags": "tony stark mandarin technology marvel action"},
    {"title": "Spider-Man", "genres": "Action Adventure", "tags": "peter parker superhero spider marvel action adventure"},
    {"title": "Spider-Man No Way Home", "genres": "Action Adventure", "tags": "peter parker multiverse spider marvel action"},
    {"title": "The Avengers", "genres": "Action Adventure", "tags": "superhero team marvel iron man thor hulk action"},
    {"title": "Captain America", "genres": "Action Adventure", "tags": "superhero marvel world war shield action adventure"},
    {"title": "Captain America Civil War", "genres": "Action Adventure", "tags": "superhero marvel team split action adventure"},
    {"title": "Thor", "genres": "Action Fantasy", "tags": "god thunder marvel hammer asgard action fantasy"},
    {"title": "Thor Ragnarok", "genres": "Action Comedy Fantasy", "tags": "thor hulk asgard comedy marvel action fantasy"},
    {"title": "Black Panther", "genres": "Action Fantasy", "tags": "wakanda african king superhero marvel action fantasy"},
    {"title": "Doctor Strange", "genres": "Fantasy Action", "tags": "magic multiverse sorcerer marvel fantasy action"},
    {"title": "Guardians of the Galaxy", "genres": "Action Comedy Sci-Fi", "tags": "space team comedy marvel scifi action"},
    {"title": "Guardians of the Galaxy 2", "genres": "Action Comedy Sci-Fi", "tags": "space team father son comedy marvel scifi"},
    {"title": "Ant-Man", "genres": "Action Comedy Sci-Fi", "tags": "small suit heist marvel comedy action scifi"},
    {"title": "Captain Marvel", "genres": "Action Sci-Fi", "tags": "female superhero marvel space action scifi"},
    {"title": "John Wick", "genres": "Action Thriller", "tags": "assassin revenge gun fight action thriller"},
    {"title": "John Wick 2", "genres": "Action Thriller", "tags": "assassin rome gun fight action thriller"},
    {"title": "John Wick 3", "genres": "Action Thriller", "tags": "assassin excommunicado survival action thriller"},
    {"title": "Mission Impossible", "genres": "Action Thriller", "tags": "spy mission impossible ethan hunt action thriller"},
    {"title": "Mission Impossible Fallout", "genres": "Action Thriller", "tags": "spy mission ethan hunt plutonium action thriller"},
    {"title": "Mad Max Fury Road", "genres": "Action Sci-Fi", "tags": "desert wasteland survival car chase action scifi"},
    {"title": "Top Gun Maverick", "genres": "Action Drama", "tags": "fighter jet pilot navy training action drama"},
    {"title": "Fast and Furious", "genres": "Action Crime", "tags": "car race street crime action"},
    {"title": "Casino Royale", "genres": "Action Thriller", "tags": "james bond spy casino action thriller"},
    {"title": "Skyfall", "genres": "Action Thriller", "tags": "james bond spy silva action thriller"},
    {"title": "Die Hard", "genres": "Action Thriller", "tags": "cop building terrorist christmas action thriller"},
    {"title": "Terminator 2", "genres": "Action Sci-Fi", "tags": "robot future time travel machine action scifi"},
    {"title": "RoboCop", "genres": "Action Sci-Fi", "tags": "robot cop future crime action scifi"},
    {"title": "Predator", "genres": "Action Sci-Fi", "tags": "alien jungle hunt soldier action scifi"},
    {"title": "Rambo", "genres": "Action War", "tags": "soldier jungle war survival action"},

    # SCI-FI
    {"title": "Dune", "genres": "Sci-Fi Adventure", "tags": "desert planet spice power scifi adventure"},
    {"title": "Dune Part Two", "genres": "Sci-Fi Adventure", "tags": "desert planet revenge scifi adventure"},
    {"title": "Avatar", "genres": "Sci-Fi Adventure", "tags": "alien planet nature humans scifi adventure"},
    {"title": "Avatar The Way of Water", "genres": "Sci-Fi Adventure", "tags": "alien ocean planet nature scifi adventure"},
    {"title": "Star Wars A New Hope", "genres": "Sci-Fi Adventure", "tags": "jedi force galaxy empire scifi adventure"},
    {"title": "Star Wars The Empire Strikes Back", "genres": "Sci-Fi Adventure", "tags": "jedi darth vader galaxy scifi adventure"},
    {"title": "Star Wars Return of the Jedi", "genres": "Sci-Fi Adventure", "tags": "jedi emperor galaxy scifi adventure"},
    {"title": "Gravity", "genres": "Sci-Fi Thriller", "tags": "space astronaut survival thriller scifi"},
    {"title": "The Martian", "genres": "Sci-Fi Adventure", "tags": "mars survival astronaut space scifi adventure"},
    {"title": "Arrival", "genres": "Sci-Fi Drama", "tags": "alien language time scifi drama"},
    {"title": "Ex Machina", "genres": "Sci-Fi Drama", "tags": "artificial intelligence robot turing test scifi drama"},
    {"title": "2001 A Space Odyssey", "genres": "Sci-Fi Drama", "tags": "space ai evolution hal scifi drama"},
    {"title": "Blade Runner", "genres": "Sci-Fi Noir", "tags": "android future replicant scifi noir"},
    {"title": "Blade Runner 2049", "genres": "Sci-Fi Drama", "tags": "android future replicant memory scifi drama"},
    {"title": "Minority Report", "genres": "Sci-Fi Thriller", "tags": "future crime prediction police scifi thriller"},
    {"title": "Total Recall", "genres": "Sci-Fi Action", "tags": "memory mars future scifi action"},
    {"title": "Elysium", "genres": "Sci-Fi Action", "tags": "future class divide space station scifi action"},
    {"title": "District 9", "genres": "Sci-Fi Drama", "tags": "alien refugee south africa scifi drama"},
    {"title": "Wall-E", "genres": "Animation Sci-Fi", "tags": "robot earth garbage love animation scifi"},
    {"title": "I Robot", "genres": "Sci-Fi Action", "tags": "robot ai future law scifi action"},

    # CRIME & THRILLER
    {"title": "Pulp Fiction", "genres": "Crime Drama", "tags": "crime gangster nonlinear story violence drama"},
    {"title": "Fight Club", "genres": "Drama Thriller", "tags": "identity soap underground fighting drama thriller"},
    {"title": "Goodfellas", "genres": "Crime Drama", "tags": "mafia gangster crime mob drama"},
    {"title": "The Godfather", "genres": "Crime Drama", "tags": "mafia family power crime drama"},
    {"title": "The Godfather Part 2", "genres": "Crime Drama", "tags": "mafia family power past present crime drama"},
    {"title": "Scarface", "genres": "Crime Drama", "tags": "drug lord crime power rise fall drama"},
    {"title": "The Silence of the Lambs", "genres": "Crime Thriller", "tags": "serial killer fbi cannibal thriller crime"},
    {"title": "Se7en", "genres": "Crime Thriller", "tags": "serial killer detective sins crime thriller"},
    {"title": "Joker", "genres": "Crime Drama", "tags": "villain origin gotham mental illness crime drama"},
    {"title": "Parasite", "genres": "Drama Thriller", "tags": "class inequality family crime korea drama thriller"},
    {"title": "The Wolf of Wall Street", "genres": "Biography Crime", "tags": "stock market greed money crime biography"},
    {"title": "Catch Me If You Can", "genres": "Biography Crime", "tags": "con artist fbi chase biography crime"},
    {"title": "American Hustle", "genres": "Crime Drama", "tags": "con artist fbi scam crime drama"},
    {"title": "Ocean's Eleven", "genres": "Crime Comedy", "tags": "heist casino team clever crime comedy"},
    {"title": "Ocean's Twelve", "genres": "Crime Comedy", "tags": "heist europe team clever crime comedy"},
    {"title": "Ocean's Thirteen", "genres": "Crime Comedy", "tags": "heist casino revenge team crime comedy"},
    {"title": "Now You See Me", "genres": "Crime Thriller", "tags": "magician heist illusion crime thriller"},
    {"title": "Heat", "genres": "Crime Drama", "tags": "cop robber cat mouse crime drama"},
    {"title": "The Departed", "genres": "Crime Drama", "tags": "undercover cop mob boston crime drama"},
    {"title": "Memento", "genres": "Mystery Thriller", "tags": "memory loss mystery investigation thriller"},
    {"title": "Knives Out", "genres": "Mystery Comedy", "tags": "murder mystery detective family comedy"},
    {"title": "Gone Girl", "genres": "Mystery Thriller", "tags": "marriage disappearance mystery thriller"},
    {"title": "Prisoners", "genres": "Crime Thriller", "tags": "kidnapping father detective crime thriller"},
    {"title": "Zodiac", "genres": "Crime Thriller", "tags": "serial killer detective newspaper crime thriller"},
    {"title": "Shutter Island", "genres": "Mystery Thriller", "tags": "asylum detective mystery thriller"},
    {"title": "The Usual Suspects", "genres": "Crime Mystery", "tags": "criminal lineup mystery story crime"},
    {"title": "No Country for Old Men", "genres": "Crime Thriller", "tags": "hitman money chase western crime thriller"},
    {"title": "Prisoners", "genres": "Crime Drama", "tags": "missing children investigation crime drama"},
    {"title": "Oldboy", "genres": "Mystery Thriller", "tags": "revenge mystery imprisonment korea thriller"},
    {"title": "The Girl with the Dragon Tattoo", "genres": "Crime Mystery", "tags": "hacker journalist mystery crime investigation"},

    # DRAMA & BIOGRAPHY
    {"title": "Forrest Gump", "genres": "Drama Romance", "tags": "life story love friendship history drama"},
    {"title": "The Shawshank Redemption", "genres": "Drama", "tags": "prison friendship hope justice drama"},
    {"title": "A Beautiful Mind", "genres": "Drama Biography", "tags": "genius mathematician mental illness biography drama"},
    {"title": "The Pursuit of Happyness", "genres": "Drama Biography", "tags": "success poverty struggle biography drama"},
    {"title": "The Social Network", "genres": "Drama Biography", "tags": "facebook startup technology betrayal biography drama"},
    {"title": "Bohemian Rhapsody", "genres": "Biography Music", "tags": "queen freddie mercury music biography drama"},
    {"title": "Rocketman", "genres": "Biography Music", "tags": "elton john music biography drama fantasy"},
    {"title": "Whiplash", "genres": "Drama Music", "tags": "drumming music ambition perfectionism drama"},
    {"title": "La La Land", "genres": "Drama Romance Music", "tags": "music love dream jazz romance drama"},
    {"title": "The Theory of Everything", "genres": "Biography Drama", "tags": "stephen hawking physics love biography drama"},
    {"title": "The Imitation Game", "genres": "Biography Drama", "tags": "alan turing enigma world war biography drama"},
    {"title": "Oppenheimer", "genres": "Biography Drama", "tags": "atomic bomb nuclear physics war biography drama"},
    {"title": "Schindler's List", "genres": "War Biography Drama", "tags": "holocaust jews germany war biography drama"},
    {"title": "12 Years a Slave", "genres": "Biography Drama", "tags": "slavery racism history biography drama"},
    {"title": "Malcolm X", "genres": "Biography Drama", "tags": "civil rights racism history biography drama"},
    {"title": "Gandhi", "genres": "Biography Drama", "tags": "independence india nonviolence biography drama"},
    {"title": "Lincoln", "genres": "Biography Drama", "tags": "president civil war slavery biography drama"},
    {"title": "Darkest Hour", "genres": "Biography Drama", "tags": "churchill world war politics biography drama"},
    {"title": "Braveheart", "genres": "Biography War", "tags": "scotland freedom war biography history"},
    {"title": "Gladiator", "genres": "Action Drama", "tags": "rome arena fight revenge action drama"},

    # ROMANCE
    {"title": "Titanic", "genres": "Drama Romance", "tags": "ship love tragedy romance history drama"},
    {"title": "The Notebook", "genres": "Drama Romance", "tags": "love story romance drama couple"},
    {"title": "Pride and Prejudice", "genres": "Drama Romance", "tags": "love marriage society england romance drama"},
    {"title": "Romeo and Juliet", "genres": "Drama Romance", "tags": "love tragedy young couple romance drama"},
    {"title": "Me Before You", "genres": "Drama Romance", "tags": "disability love caretaker romance drama"},
    {"title": "The Fault in Our Stars", "genres": "Drama Romance", "tags": "cancer love teenagers romance drama"},
    {"title": "A Walk to Remember", "genres": "Drama Romance", "tags": "love illness young couple romance drama"},
    {"title": "Crazy Rich Asians", "genres": "Comedy Romance", "tags": "wealth singapore love family romance comedy"},
    {"title": "To All the Boys I've Loved Before", "genres": "Comedy Romance", "tags": "letters love high school romance comedy"},
    {"title": "About Time", "genres": "Drama Romance Sci-Fi", "tags": "time travel love family romance drama"},
    {"title": "500 Days of Summer", "genres": "Drama Romance", "tags": "love loss relationship nonlinear romance drama"},
    {"title": "Eternal Sunshine of the Spotless Mind", "genres": "Drama Romance Sci-Fi", "tags": "memory love erase relationship scifi romance"},
    {"title": "Her", "genres": "Drama Romance Sci-Fi", "tags": "ai love operating system romance scifi drama"},
    {"title": "Before Sunrise", "genres": "Drama Romance", "tags": "strangers night city love romance drama"},
    {"title": "Atonement", "genres": "Drama Romance War", "tags": "love war misunderstanding romance drama"},

    # HORROR
    {"title": "Get Out", "genres": "Horror Thriller", "tags": "racism mind control horror thriller"},
    {"title": "A Quiet Place", "genres": "Horror Thriller", "tags": "monsters sound silence survival horror thriller"},
    {"title": "It", "genres": "Horror", "tags": "clown fear children horror"},
    {"title": "It Chapter Two", "genres": "Horror", "tags": "clown fear adults return horror"},
    {"title": "The Conjuring", "genres": "Horror", "tags": "ghost haunted house paranormal horror"},
    {"title": "The Conjuring 2", "genres": "Horror", "tags": "ghost haunted england paranormal horror"},
    {"title": "Hereditary", "genres": "Horror Drama", "tags": "family cult grief supernatural horror drama"},
    {"title": "Midsommar", "genres": "Horror Drama", "tags": "cult sweden daylight horror drama"},
    {"title": "The Shining", "genres": "Horror Thriller", "tags": "hotel haunted writer madness horror thriller"},
    {"title": "Halloween", "genres": "Horror Thriller", "tags": "masked killer night horror thriller"},
    {"title": "Scream", "genres": "Horror Mystery", "tags": "masked killer teens mystery horror"},
    {"title": "Annabelle", "genres": "Horror", "tags": "doll haunted paranormal horror"},
    {"title": "Insidious", "genres": "Horror", "tags": "astral projection haunted child horror"},
    {"title": "Sinister", "genres": "Horror Thriller", "tags": "writer supernatural crime horror thriller"},
    {"title": "Us", "genres": "Horror Thriller", "tags": "doppelganger family survival horror thriller"},

    # ANIMATION
    {"title": "Toy Story", "genres": "Animation Comedy", "tags": "toys friendship adventure animation comedy"},
    {"title": "Toy Story 3", "genres": "Animation Drama", "tags": "toys growing up college animation drama"},
    {"title": "Finding Nemo", "genres": "Animation Adventure", "tags": "fish ocean father son animation adventure"},
    {"title": "Finding Dory", "genres": "Animation Adventure", "tags": "fish memory ocean adventure animation"},
    {"title": "The Lion King", "genres": "Animation Drama", "tags": "lion africa pride king animation drama"},
    {"title": "Frozen", "genres": "Animation Fantasy", "tags": "ice snow princess magic animation fantasy"},
    {"title": "Frozen 2", "genres": "Animation Fantasy", "tags": "ice snow sisters mystery magic animation fantasy"},
    {"title": "Moana", "genres": "Animation Adventure", "tags": "ocean island girl adventure animation"},
    {"title": "Coco", "genres": "Animation Drama", "tags": "music mexico death family animation drama"},
    {"title": "Up", "genres": "Animation Adventure", "tags": "balloon house adventure old man animation"},
    {"title": "Inside Out", "genres": "Animation Drama", "tags": "emotions mind girl animation drama"},
    {"title": "Shrek", "genres": "Animation Comedy", "tags": "ogre fairy tale comedy animation"},
    {"title": "Shrek 2", "genres": "Animation Comedy", "tags": "ogre far far away family comedy animation"},
    {"title": "Spirited Away", "genres": "Animation Fantasy", "tags": "spirit world magic girl japan animation fantasy"},
    {"title": "Your Name", "genres": "Animation Romance", "tags": "body swap love destiny japan animation romance"},
    {"title": "Princess Mononoke", "genres": "Animation Fantasy", "tags": "nature forest spirits japan animation fantasy"},
    {"title": "Howl's Moving Castle", "genres": "Animation Fantasy", "tags": "wizard castle war magic japan animation"},
    {"title": "Kung Fu Panda", "genres": "Animation Comedy", "tags": "panda martial arts comedy animation"},
    {"title": "How to Train Your Dragon", "genres": "Animation Adventure", "tags": "dragon viking friendship animation adventure"},
    {"title": "Zootopia", "genres": "Animation Comedy", "tags": "animals city police comedy animation"},

    # SPORT & MOTIVATION
    {"title": "Rocky", "genres": "Drama Sport", "tags": "boxing underdog training sport drama"},
    {"title": "Rocky Balboa", "genres": "Drama Sport", "tags": "boxing comeback sport drama"},
    {"title": "Remember the Titans", "genres": "Drama Sport", "tags": "football team race unity sport drama"},
    {"title": "Moneyball", "genres": "Drama Sport", "tags": "baseball statistics analytics sport drama"},
    {"title": "The Blind Side", "genres": "Drama Sport", "tags": "football family adoption sport drama"},
    {"title": "Million Dollar Baby", "genres": "Drama Sport", "tags": "boxing female trainer sport drama"},
    {"title": "Creed", "genres": "Drama Sport", "tags": "boxing legacy rocky sport drama"},
    {"title": "Rush", "genres": "Drama Sport", "tags": "formula one racing rivalry sport drama"},
    {"title": "Ford v Ferrari", "genres": "Drama Sport", "tags": "racing lemans car sport drama"},
    {"title": "Dangal", "genres": "Drama Sport", "tags": "wrestling india daughter sport drama biography"},
    {"title": "MS Dhoni The Untold Story", "genres": "Biography Sport", "tags": "cricket india captain sport biography drama"},
    {"title": "Lagaan", "genres": "Drama Sport", "tags": "cricket india british colonialism sport drama"},
    {"title": "Chak De India", "genres": "Drama Sport", "tags": "hockey india women sport drama"},
    {"title": "Jersey", "genres": "Drama Sport", "tags": "cricket comeback father sport drama"},

    # BOLLYWOOD
    {"title": "3 Idiots", "genres": "Comedy Drama", "tags": "college friends engineering india comedy drama"},
    {"title": "Taare Zameen Par", "genres": "Drama", "tags": "dyslexia child teacher india drama"},
    {"title": "PK", "genres": "Comedy Drama Sci-Fi", "tags": "alien india religion comedy drama"},
    {"title": "Dilwale Dulhania Le Jayenge", "genres": "Romance Drama", "tags": "love india europe romance drama"},
    {"title": "Kabhi Khushi Kabhie Gham", "genres": "Drama Romance", "tags": "family love india romance drama"},
    {"title": "Koi Mil Gaya", "genres": "Sci-Fi Drama", "tags": "alien friendship india scifi drama"},
    {"title": "Krrish", "genres": "Action Sci-Fi", "tags": "superhero india action scifi"},
    {"title": "Bajrangi Bhaijaan", "genres": "Drama", "tags": "pakistan india child innocence drama"},
    {"title": "Sultan", "genres": "Drama Sport", "tags": "wrestling comeback love sport drama"},
    {"title": "Bahubali The Beginning", "genres": "Action Drama", "tags": "kingdom war india epic action drama"},
    {"title": "Bahubali The Conclusion", "genres": "Action Drama", "tags": "kingdom revenge india epic action drama"},
    {"title": "RRR", "genres": "Action Drama", "tags": "freedom fighters india british action drama"},
    {"title": "KGF Chapter 1", "genres": "Action Drama", "tags": "gold mine power india action drama"},
    {"title": "KGF Chapter 2", "genres": "Action Drama", "tags": "gold mine revenge power india action drama"},
    {"title": "Pushpa", "genres": "Action Drama", "tags": "smuggling forest india action drama"},
    {"title": "Uri The Surgical Strike", "genres": "Action War", "tags": "army india pakistan war action"},
    {"title": "Article 15", "genres": "Crime Drama", "tags": "caste discrimination india police crime drama"},
    {"title": "Andhadhun", "genres": "Crime Thriller", "tags": "blind musician murder crime thriller india"},
    {"title": "Drishyam", "genres": "Crime Thriller", "tags": "family secret crime thriller india"},
    {"title": "Queen", "genres": "Drama", "tags": "solo travel self discovery india drama"},

    # COMEDY
    {"title": "The Grand Budapest Hotel", "genres": "Comedy Drama", "tags": "hotel europe mystery comedy drama"},
    {"title": "Home Alone", "genres": "Comedy Family", "tags": "kid burglar trap comedy family"},
    {"title": "The Hangover", "genres": "Comedy", "tags": "vegas friends bachelor party comedy"},
    {"title": "Superbad", "genres": "Comedy", "tags": "teens party friendship comedy"},
    {"title": "Mean Girls", "genres": "Comedy Drama", "tags": "high school girls popularity comedy drama"},
    {"title": "Bridesmaids", "genres": "Comedy Romance", "tags": "wedding friendship comedy romance"},
    {"title": "The Mask", "genres": "Comedy Action", "tags": "mask transformation comedy action"},
    {"title": "Ace Ventura", "genres": "Comedy", "tags": "detective animals comedy"},
    {"title": "Dumb and Dumber", "genres": "Comedy", "tags": "road trip friends stupid comedy"},
    {"title": "Mrs Doubtfire", "genres": "Comedy Drama", "tags": "disguise father family comedy drama"},
    {"title": "Jumanji", "genres": "Comedy Adventure", "tags": "board game jungle adventure comedy"},
    {"title": "Night at the Museum", "genres": "Comedy Fantasy", "tags": "museum exhibits alive comedy fantasy"},

    # WAR
    {"title": "Dunkirk", "genres": "War Drama", "tags": "world war beach rescue soldiers war drama"},
    {"title": "Saving Private Ryan", "genres": "War Drama", "tags": "world war soldiers mission war drama"},
    {"title": "1917", "genres": "War Drama", "tags": "world war mission trench soldiers war drama"},
    {"title": "Hacksaw Ridge", "genres": "War Biography", "tags": "medic war no weapon biography drama"},
    {"title": "Full Metal Jacket", "genres": "War Drama", "tags": "vietnam soldier training war drama"},
    {"title": "Apocalypse Now", "genres": "War Drama", "tags": "vietnam jungle madness war drama"},
    {"title": "Platoon", "genres": "War Drama", "tags": "vietnam jungle soldiers war drama"},
    {"title": "The Hurt Locker", "genres": "War Thriller", "tags": "iraq bomb disposal war thriller"},
    {"title": "American Sniper", "genres": "War Biography", "tags": "sniper iraq military biography war"},
    {"title": "Fury", "genres": "War Drama", "tags": "tank world war soldiers war drama"},
]

@st.cache_data
def build_model():
    df = pd.DataFrame(movies_data)
    tfidf = TfidfVectorizer(stop_words='english')
    matrix = tfidf.fit_transform(df['tags'])
    similarity = cosine_similarity(matrix)
    return df, similarity

def recommend(movie, df, similarity):
    matches = df[df['title'].str.lower() == movie.lower()]
    if matches.empty:
        return None
    idx = matches.index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = [s for s in scores if s[0] != idx][:6]
    return df.iloc[[s[0] for s in scores]]

# ── Streamlit App ─────────────────────────────────────────────
st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Select a movie you like and get similar recommendations instantly!")
st.divider()

df, similarity = build_model()

movie_list = sorted(df['title'].tolist())
selected = st.selectbox("🎥 Choose a Movie:", movie_list)

if st.button("🍿 Get Recommendations"):
    results = recommend(selected, df, similarity)

    if results is None:
        st.error("Movie not found!")
    else:
        st.divider()
        st.subheader(f"Movies similar to **{selected}**:")
        st.write("")

        cols = st.columns(2)
        for i, (_, row) in enumerate(results.iterrows()):
            with cols[i % 2]:
                st.info(f"🎬 **{row['title']}**\n\n🎭 {row['genres']}")

st.divider()
st.caption("Day 4 of 30-Day AI/ML Challenge by Udit Narayan Mohanty")