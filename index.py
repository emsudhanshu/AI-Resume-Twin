import sys
import os 
import shutil 
import json 

from llama_index.core import VectorStoreIndex, Document
from llama_index.core import StorageContext, load_index_from_storage 
from llama_index.llms.ollama import Ollama as OllamaLLM
from llama_index.embeddings.ollama import OllamaEmbedding

OLLAMA_BASE_URL = "http://localhost:11434"
LLM_MODEL = "llama3"
EMBEDDING_MODEL = "all-minilm" 
JSON_FILE_PATH = "resume_data.json"
STORAGE_DIR = "./storage" 
PROMPT_FILE_PATH = "system_prompt.txt"

with open(PROMPT_FILE_PATH, 'r') as f:
    SYSTEM_PROMPT_TEMPLATE = f.read()

# function to delete cache (vector db)
def clear_cache():
    # check if the storage directory exists
    if os.path.exists(STORAGE_DIR):
        print(f"Clearing old index cache in {STORAGE_DIR}...")
        try:
            # remove the directory and all its contents
            shutil.rmtree(STORAGE_DIR)
            print("Cache cleared successfully.")
        except Exception as e:
            # print error if something goes wrong
            print(f"Failed to clear cache: {e}")
    else:
        # if the directory is not there, nothing to delete
        print("No existing index cache found to clear.")


# Loads the index from storage if it exists, otherwise creates a new one
def load_or_create_index(documents, embed_model):    
    # Check if the 'storage' folder (our cache) already exists
    if not os.path.exists(STORAGE_DIR):
        print("--- 3. Creating Index and Vector Database ---")
        try:
            # create a new index from the documents
            # This is where the text is converted into number vectors (embeddings)
            index = VectorStoreIndex.from_documents(
                documents,
                embed_model=embed_model,
                show_progress=True
            )
            print("Index created successfully. Saving it now...")
            
            # save the index so we can load it next time
            # This writes the index files (like docstore.json) to the 'storage' folder
            index.storage_context.persist(persist_dir=STORAGE_DIR)
            print(f"Index saved to {STORAGE_DIR}.")
            return index
        except Exception as e:
            print(f"Failed to create the index. Error: {e}")
            sys.exit(1)
    else:
        # If the 'storage' folder exists, we load the saved index instead of rebuilding
        print(f"--- 3. Loading Index from existing cache in {STORAGE_DIR} ---")
        try:
            # load the saved index from disk (reading the cached files)
            storage_context = StorageContext.from_defaults(persist_dir=STORAGE_DIR)
            index = load_index_from_storage(storage_context, embed_model=embed_model)
            print("Index loaded from cache successfully.")
            return index
        except Exception as e:
            # if loading fails (e.g., cached files are corrupted), clear old cache and try again
            print(f"Loading failed ({e}). Clearing cache and rebuilding...")
            # We call clear_cache() to delete the 'storage' folder
            clear_cache()
            # Then we call this function again, which will now go into the 'if not os.path.exists' block to rebuild
            return load_or_create_index(documents, embed_model)


def initialize_rag_system(rebuild_cache=False): # This function is getting everything ready to chat
    """Initializes the Ollama models and creates the VectorStoreIndex."""
    print("--- 1. Initializing RAG System ---")

    # If the user is asking us to, we are clearing the saved data cache
    if rebuild_cache:
        clear_cache()

    # 0. We are loading JSON content from an external file and formatting the system prompt
    try:
        # We are opening the resume file
        with open(JSON_FILE_PATH, 'r') as f:
            resume_data = json.load(f)
            resume_json_str = json.dumps(resume_data, indent=2)
            # We are putting the resume text right into the brain's instructions (the system prompt)
            final_system_prompt = SYSTEM_PROMPT_TEMPLATE.format(RESUME_JSON_CONTENT=resume_json_str)
            print(f"Loaded structured data from {JSON_FILE_PATH}.")
    except FileNotFoundError:
        print(f"Error: Structured JSON file not found at {JSON_FILE_PATH}.")
        print("HINT: We are suggesting you create a file named 'resume_data.json' with your resume's JSON content.")
        sys.exit(1)
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON format in {JSON_FILE_PATH}.")
        sys.exit(1)

    # 1. We are setting up Ollama LLM and Embedding Model
    try:
        # We are configuring the main brain model (llama3) from Ollama
        llm = OllamaLLM(
            model=LLM_MODEL, 
            base_url=OLLAMA_BASE_URL,
            system_prompt=final_system_prompt, # ⬅️ We are giving the brain its instructions and the resume data
            # We are setting context and maximum tokens for better performance
            context_window=4096, 
            max_tokens=2048
        )
        # We are configuring the embedding model, which is turning words into numbers
        embed_model = OllamaEmbedding(model_name=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)
        print(f"Ollama LLM ({LLM_MODEL}) and Embedding ({EMBEDDING_MODEL}) configured.")
    except Exception as e:
        print(f"Failed to connect to Ollama. Is the server running at {OLLAMA_BASE_URL}? (Error: {e})")
        if "model" in str(e) and "not found" in str(e):
             print(f"HINT: We are reminding you to run 'ollama pull {LLM_MODEL}' and 'ollama pull {EMBEDDING_MODEL}' in your terminal.")
        sys.exit(1)

    # 2. We are using a single Document for RAG to ensure the indexing is working
    # We are making the resume text the one thing the RAG system is going to read
    documents = [
        Document(text=resume_json_str, metadata={"source": JSON_FILE_PATH})
    ]
    print(f"--- 2. Using JSON content as the sole document source for RAG ---")
    
    # 3. We are calling the function to load or create the Index
    # This process is either loading the saved cache or it is creating a new one
    index = load_or_create_index(documents, embed_model)

    # 4. We are creating the Chat Engine (RAG pipeline with memory)
    chat_engine = index.as_chat_engine(
        chat_mode="condense_question", # This is making sure the bot is remembering what we were discussing
        llm=llm,
        similarity_top_k=5, # We are telling the RAG system to find the top 5 most relevant parts of the resume
        verbose=True 
    )
    

    return chat_engine

def chat_loop(chat_engine):
    """starts the interactive chat loop."""
    # printing blank lines for space
    print("\n" * 2)
    # printing the bot's name and model info
    print(f"resume - conversational rag bot (ollama/{LLM_MODEL})")
    print("==============================================")
    # telling the user what to ask
    print("ask me anything, about the resume")
    print("type 'exit' or 'quit' to end the chat.")
    print("type 'rebuild' to force a full index recreation.") 

    # this loop is running forever until we exit
    while True:
        # waiting for the user to type their question
        prompt = input("\nyour query > ")
        
        # checking if the user is leaving the chat
        if prompt.lower() in ["quit", "exit"]:
            print("session ended. goodbye!")
            # stopping the loop
            break
            
        # checking if we are restarting the index
        if prompt.lower() == "rebuild":
            print("\nrebuilding index. please wait...")
            global rag_engine
            # we are restarting the whole system and clearing the cache
            rag_engine = initialize_rag_system(rebuild_cache=True)
            print("\nindex rebuilt. resuming chat.")
            # skipping the rest of the loop for this turn
            continue 

        # checking if the user typed nothing
        if not prompt.strip():
            # going back to the top of the loop
            continue

        try:
            # sending the question to the chat engine to get an answer
            response = chat_engine.chat(prompt)

            print("\nbot response:")
            print("-" * 50)
            print(response.response)
            print("-" * 50)

        # if something goes wrong, we are catching the error
        except Exception as e:
            print(f"an error occurred during query generation: {e}")
            # making sure ollama is running
            print("ensure ollama is running and the models are available.")

if __name__ == "__main__":
    # Checking if a 'rebuild' argument was passed on startup
    force_rebuild = len(sys.argv) > 1 and sys.argv[1].lower() == 'rebuild'
    
    rag_engine = initialize_rag_system(rebuild_cache=force_rebuild)
    chat_loop(rag_engine)
