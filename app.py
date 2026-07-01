import streamlit as st
import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
import time
import json
import requests
import os
import random
from dotenv import load_dotenv
from google import genai
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

load_dotenv()

client = genai.Client()

def get_playlist_id(url):
    if "list=" in url:
        playlist_id = url.split("list=")[-1].split("&")[0]
    # ChromaDB requires names to be alphanumeric and lowercase
        return f"playlist_{playlist_id.lower()}"
    return "default_playlist"


class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        self.client = client

    def __call__(self,input:Documents) -> Embeddings:
        response = self.client.models.embed_content(
            model = "gemini-embedding-001",
            contents = input
        )
        return [embed.values for embed in response.embeddings]

db_client = chromadb.PersistentClient(path='./youtube_rag_db')


def extract_metadata_from_playlist(playlist_url):

    cache_file = 'playlist_cache.json'
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Macintosh; ARM Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9"
    })
    ytt_api = YouTubeTranscriptApi(http_client=session)
    ydl_opts = {
        'extract_flat' : True, 
        'skip_download' : True
    }

    video_metadata = []

    # if file exists, load the cache, else create an empty cache
    if os.path.exists(cache_file):
        with open(cache_file, "r") as f:
            cache = json.load(f)
                    
    else:
        cache ={}

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            playlist_dict = ydl.extract_info(playlist_url, download=False)

            if 'entries' in playlist_dict:
                for index, entry in enumerate(playlist_dict['entries'], start=1):
                    if not entry:
                        continue

                    video_id = entry.get('id')
                    video_index = entry.get('playlist_index') or index 
                    video_title = entry.get('title')

                    clean_url = f"https://youtu.be/{video_id}"


                    # Setting a fallback value so the script doesn't crash if captions fail
                    transcript = None 
                    
                    if video_id in cache:
                        print(f"⏭️ Skipping YouTube! Loaded from cache: {video_title}")
                        transcript = cache[video_id] # loading from the cache

                    else:
                    # getting the transcript:
                        try:
                            trans_obj = ytt_api.fetch(video_id)  
                            transcript = trans_obj.to_raw_data() 
                            print(f"✅ Fetched: {video_title}")

                            # saving it to the cache
                            cache[video_id] = transcript
                            with open(cache_file, "w") as f:
                                json.dump(cache,f)
                            
                            # 2 to 5 second random delay to mimic a human
                            time.sleep(random.uniform(2, 5))

                        except Exception as e:
                            print(f"❌ No transcript for '{video_title}': {e}")

                    video_data = {
                        'video_id': video_id,
                        'video_number': video_index,
                        'video_title': video_title,
                        'video_url': clean_url,
                        'transcript': transcript
                    }

                    video_metadata.append(video_data)
        
        except Exception as e:
            print(f'Error fetching the playlist details {e}')

    return video_metadata


def chunked_transcript(parsed_playlist,chunked_length = 60):
    chunked_data = []
    for video in parsed_playlist:
        raw_transcript = video.get('transcript') # usefull in getting info from list of dict

        if not raw_transcript:
            continue
        
        current_text_block = []
        chunk_start_time = raw_transcript[0]['start']

        for i in raw_transcript:
            current_text_block.append(i['text'])

            if i['start'] - chunk_start_time >= chunked_length: # i.e duration is 60s or little bit bigger

                chunked_data.append({
                    'video_id': video['video_id'],
                    'video_number': video['video_number'],
                    'video_title': video['video_title'],
                    'text': " ".join(current_text_block), # otherwise we will have a list of strings, but we want continous text
                    'start_time': chunk_start_time,
                    'video_url': f"{video['video_url']}?t={int(chunk_start_time)}"
                })
                # resetting the varibles
                current_text_block = []
                chunk_start_time = i['start'] # setting it to the start time of the chunk where we stopped appending i.e after approx 60s

        # Catch any remaining text at the end of the video that didn't hit 60s
        if current_text_block:
            chunked_data.append({
                'video_id': video['video_id'],
                'video_number': video['video_number'],
                'video_title': video['video_title'],
                'text': " ".join(current_text_block),
                'start_time': chunk_start_time,
                'video_url': f"{video['video_url']}?t={int(chunk_start_time)}"
            })

    return chunked_data

def insert_into_chroma(chunked_data,collection):
    batch_size = 90  # so that we not reach the api's limit
    for i in range(0,len(chunked_data),batch_size):
        batch = chunked_data[i:i+batch_size]
        collection.add(
            documents = [chunk['text'] for chunk in batch],
            metadatas = [{
                'video_id': chunk['video_id'],
                'video_title': chunk['video_title'],
                'start_time': chunk['start_time'],
                'video_url': chunk['video_url']
            } for chunk in batch],
            ids = [f"{chunk['video_id']}_{chunk['start_time']}" for chunk in batch]
        )
        time.sleep(60) # the api i am using has a limit of processing 100 chunks per minute

# UI mode 1: url pasting and processing
st.set_page_config(page_title = 'Youtube AI Tutor', page_icon= "🎓")

if 'db_ready' not in st.session_state:
    st.session_state.db_ready = False

if not st.session_state.db_ready:
    st.write("Paste the Youtube playlist url to build your custom AI database")
    playlist_url = st.text_input("Youtube URL: ")

    if st.button("Initialize Tutor Engine"):
        if playlist_url:
            # getting the collection's name
            col_name = get_playlist_id(playlist_url)
            st.session_state.current_collection_name = col_name

            exisisting_col_name = [c.name for c in db_client.list_collections()]

            if col_name in exisisting_col_name:
                st.write("Database found, loading instantly")
                
                collection = db_client.get_collection(
                    name = col_name,
                    embedding_function = GeminiEmbeddingFunction()
                )
                st.session_state.db_ready = True
                time.sleep(1)
                st.rerun()
            
            else:
                with st.spinner("Fetching transcripts and building database....."):
                    collection = db_client.get_or_create_collection(
                        name = col_name,
                        embedding_function = GeminiEmbeddingFunction()
                    )
                    youtube_metadata = extract_metadata_from_playlist(playlist_url)
                    chunked_data = chunked_transcript(youtube_metadata)
                    insert_into_chroma(chunked_data, collection)

                    st.session_state.db_ready = True
                    st.rerun()
        else:
            st.write("Please enter a valid url")
    
else:
    # Every time the app reruns, it reconnects using the saved name
    col_name = st.session_state.current_collection_name
    collection = db_client.get_collection(
            name=col_name,
            embedding_function=GeminiEmbeddingFunction()
    )

    st.success("🚀 Database fully loaded and locked into memory!")

    if st.button("Back to Home (Load different playlist)"):
        st.session_state.db_ready = False
        st.session_state.messages = [] 
        st.rerun()
        
    st.write('-----')

# UI mode 2: Chat interface

    #initialize memory bank for chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    #Draw existing chat history to the screen
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if user_question := st.chat_input("Ask anything about the playlist..."):
        
        # displaying the user's question on the chat
        with st.chat_message("user"):
            st.markdown(user_question)
            # storing the chat in the session_state
        st.session_state.messages.append({"role":"user", "content": user_question})

        results = collection.query(
            query_texts=[user_question], 
            n_results=5  # getting the top 5 results
        )

        retrieved_texts = results['documents'][0]
        retrieved_metadata = results['metadatas'][0]
        
        context_string = ""
        for i, text in enumerate(retrieved_texts):
            video_title = retrieved_metadata[i]['video_title']
            start_time = retrieved_metadata[i]['start_time']
            context_string += f"--- Source: {video_title} (Timestamp: {start_time}s) ---\n"
            context_string += f"URL: {retrieved_metadata[i]['video_url']}\n"
            context_string += f"{text}\n\n"
            
        final_prompt = f"""You are a helpful and highly accurate analytical assistant. 
Your primary task is to answer the user's question based strictly on the information provided in the context below.

Strict Rules:
1. Use ONLY the provided context to answer the question. Do not rely on outside knowledge or assumptions.
2. If the answer cannot be found within the provided context, you must clearly state: "I cannot find the exact answer in the provided information." Do not guess or attempt to fill in the gaps.
3. If the context contains conflicting information, summarize the different viewpoints objectively.
4. Link Inclusion Rule: If the user asks where a topic/concept is taught, or requests a source, you MUST extract the corresponding video URL from the context. Format it as an explicit, clickable Markdown link using the video's title as the display text, like this: [Watch: Video Title](video_url).

CONTEXT:
{context_string}

USER QUESTION:
{user_question}
"""


        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            message_placeholder.markdown("Analyzing the database....")

            result = client.models.generate_content(
                model = 'gemini-2.5-flash',
                contents = final_prompt
            )

            final_ans = result.text
            message_placeholder.markdown(final_ans)
        
        st.session_state.messages.append({"role":"assistant", "content": final_ans})




