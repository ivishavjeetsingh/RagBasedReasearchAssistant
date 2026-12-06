import os
import chromadb
from chromadb.utils import embedding_functions

# Import Phase 3 preprocessing pipeline
from ingest import run_preprocessing_pipeline


# ============================================================
# CONFIGURATION
# ============================================================

# ChromaDB will be stored permanently in this folder
CHROMA_PATH = os.path.join("data", "chroma_db")

# Name of our ChromaDB collection
COLLECTION_NAME = "cybersecurity_papers"

# Number of chunks processed at one time
BATCH_SIZE = 50


# ============================================================
# PHASE 4: EMBEDDING & VECTOR DATABASE
# ============================================================

def create_vector_db():

    print("=" * 60)
    print("       PHASE 4: EMBEDDING & VECTOR DATABASE")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Run Phase 3 preprocessing pipeline
    # --------------------------------------------------------

    print("\nRunning Phase 3 preprocessing pipeline...")

    chunks = run_preprocessing_pipeline()

    if not chunks:

        print("\nNo chunks found.")
        print("Please make sure your PDFs are present in data/pdfs/.")

        return

    print(
        f"\nSuccessfully received "
        f"{len(chunks)} chunks from Phase 3."
    )


    # --------------------------------------------------------
    # 2. Create persistent ChromaDB client
    # --------------------------------------------------------

    absolute_chroma_path = os.path.abspath(
        CHROMA_PATH
    )

    print(
        f"\nInitializing ChromaDB at:"
        f"\n{absolute_chroma_path}"
    )

    client = chromadb.PersistentClient(
        path=CHROMA_PATH
    )


    # --------------------------------------------------------
    # 3. Load Sentence-Transformer embedding model
    # --------------------------------------------------------

    print("\nLoading Sentence-Transformer model...")

    print(
        "Model: all-MiniLM-L6-v2"
    )

    print(
        "The model may download automatically "
        "during the first run."
    )

    sentence_transformer_ef = (
        embedding_functions
        .SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    print(
        "Embedding model loaded successfully."
    )


    # --------------------------------------------------------
    # 4. Create or open ChromaDB collection
    # --------------------------------------------------------

    print(
        f"\nCreating/opening collection:"
        f" {COLLECTION_NAME}"
    )

    collection = client.get_or_create_collection(

        name=COLLECTION_NAME,

        embedding_function=sentence_transformer_ef
    )

    print(
        "ChromaDB collection ready."
    )


    # --------------------------------------------------------
    # 5. Prepare data
    # --------------------------------------------------------

    texts = []
    metadatas = []
    ids = []

    for chunk in chunks:

        texts.append(
            chunk["text"]
        )

        metadatas.append(
            chunk["metadata"]
        )

        ids.append(
            chunk["metadata"]["chunk_id"]
        )


    print(
        f"\nPrepared {len(texts)} chunks "
        "for embedding."
    )


    # --------------------------------------------------------
    # 6. Generate embeddings and store in ChromaDB
    # --------------------------------------------------------

    print(
        "\nConverting text chunks into "
        "vector embeddings..."
    )

    print(
        "Storing embeddings and metadata "
        "in ChromaDB..."
    )

    print()


    for i in range(
        0,
        len(texts),
        BATCH_SIZE
    ):

        batch_texts = texts[
            i:i + BATCH_SIZE
        ]

        batch_metadatas = metadatas[
            i:i + BATCH_SIZE
        ]

        batch_ids = ids[
            i:i + BATCH_SIZE
        ]


        # ----------------------------------------------------
        # upsert = insert new records or update existing ones
        # ----------------------------------------------------

        collection.upsert(

            documents=batch_texts,

            metadatas=batch_metadatas,

            ids=batch_ids
        )


        end_number = min(
            i + BATCH_SIZE,
            len(texts)
        )


        print(
            f" -> Processed items "
            f"{i + 1} to {end_number} "
            f"out of {len(texts)}"
        )


    # --------------------------------------------------------
    # 7. Verify database
    # --------------------------------------------------------

    total_items = collection.count()


    # --------------------------------------------------------
    # 8. Final result
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print(
        "SUCCESS!"
    )

    print(
        f"{len(texts)} chunks processed."
    )

    print(
        f"{total_items} items currently stored "
        f"in the ChromaDB collection."
    )

    print(
        f"Database location:"
        f"\n{absolute_chroma_path}"
    )

    print(
        "\nEmbedding generation completed."
    )

    print(
        "ChromaDB integration completed."
    )

    print(
        "Phase 4 embedding + vector database "
        "setup is complete."
    )

    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":

    create_vector_db()