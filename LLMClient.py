import sys

sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import json
import pandas as pd
import psycopg2
import ollama

from docling.document_converter import DocumentConverter
from sentence_transformers import SentenceTransformer
from pgvector.psycopg2 import register_vector



# =====================================================
# CONFIG
# =====================================================

PDF_PATH = "resources/sample_enterprise_rag_pdf.pdf"


from huggingface_hub import HfApi

import yaml

with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

token = config.get("api", {}).get("HF_TOKEN")
pswd1 = config.get("api", {}).get("PSWD")
api = HfApi(token=token)

print(api.whoami())

DB_CONFIG = {
    "host": "localhost",
    "port": 5432,
    "dbname": "ragdb",
    "user": "postgres",
    "password": pswd1
}

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

LLM_MODEL = "qwen2.5"


# =====================================================
# DB CONNECTION
# =====================================================

conn = psycopg2.connect(**DB_CONFIG)

conn.autocommit = True


register_vector(conn)


cursor = conn.cursor()


# =====================================================
# EMBEDDING MODEL
# =====================================================

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)


# =====================================================
# DOCLING
# =====================================================

converter = DocumentConverter()

# =====================================================
# PARSE PDF
# =====================================================

print("\nParsing PDF...\n")

result = converter.convert(PDF_PATH)

document = result.document

print("\nPDF Parsed Successfully\n")

# =====================================================
# PROCESS TABLES
# =====================================================

for table_index, table in enumerate(document.tables):

    print(f"\nTABLE {table_index + 1}\n")

    try:

        df = table.export_to_dataframe()

        pd.set_option('display.max_columns', None)

        pd.set_option('display.width', None)

        pd.set_option('display.max_colwidth', None)

        print(df)

    except Exception as e:

        print(e)


# =====================================================
# CREATE SEMANTIC TEXT
# =====================================================

print("\nCREATING SEMANTIC CHUNKS...\n")

all_chunks = []

for table in document.tables:

    df = table.export_to_dataframe()

    for _, row in df.iterrows():

        row_dict = {}

        for col in df.columns:

            value = row[col]

            if pd.isna(value):

                value = ""

            row_dict[str(col)] = str(value)

        semantic_text = ""

        columns = list(row_dict.keys())

        if len(columns) >= 2:

            entity = row_dict[columns[0]]

            for col in columns[1:]:

                semantic_text += (
                    f"For '{entity}', "
                    f"{col} is "
                    f"'{row_dict[col]}'. "
                )

        print("\n====================")
        print("SEMANTIC TEXT")
        print("====================\n")

        print(semantic_text)

        all_chunks.append(
            {
                "raw_json": row_dict,
                "semantic_text": semantic_text
            }
        )


print("\nTOTAL CHUNKS CREATED:\n")

print(len(all_chunks))

# =====================================================
# CREATE EMBEDDINGS
# =====================================================

print("\nCREATING EMBEDDINGS...\n")

for chunk in all_chunks:

    embedding = embedding_model.encode(
        chunk["semantic_text"]
    )

    chunk["embedding"] = embedding.tolist()

print("\nEMBEDDINGS CREATED\n")

# =====================================================
# INSERT INTO POSTGRES
# =====================================================

insert_query = """
INSERT INTO rag_chunks
(
    document_name,
    chunk_type,
    raw_json,
    semantic_text,
    embedding
)
VALUES (%s, %s, %s, %s, %s)
"""

print("\nINSERTING INTO POSTGRES...\n")

cursor.execute(
    "DELETE FROM rag_chunks"
)

for chunk in all_chunks:

    cursor.execute(
        insert_query,
        (
            "sample_enterprise_rag_pdf.pdf",

            "table_row",

            json.dumps(chunk["raw_json"]),

            chunk["semantic_text"],

            chunk["embedding"]
        )
    )

print("\nDATA INSERTED SUCCESSFULLY\n")

# =====================================================
# INTERACTIVE QUERY LOOP
# =====================================================

while True:

    query = input(
        "\nAsk Question (type exit to quit):\n\n"
    )

    if query.lower() == "exit":

        break

    query_embedding = embedding_model.encode(
        query
    ).tolist()

    search_query = """
    SELECT
        semantic_text,
        embedding <=> %s::vector AS distance
    FROM rag_chunks
    ORDER BY distance
    LIMIT 3;
    """

    cursor.execute(
        search_query,
        (
            query_embedding,
        )
    )

    results = cursor.fetchall()

    print("\nTOP RESULTS:\n")

    contexts = []

    for row in results:

        print("\n====================\n")

        print(row[0])

        print(f"\nDistance: {row[1]}")

        contexts.append(row[0])

    # ============================================
    # CREATE FINAL CONTEXT
    # ============================================

    final_context = "\n".join(contexts)

    # ============================================
    # LLM PROMPT
    # ============================================

    prompt = f"""
You are a helpful enterprise assistant.

Answer ONLY from the provided context.

Context:
{final_context}

Question:
{query}

Answer:
"""

    # ============================================
    # CALL LLM
    # ============================================

    response = ollama.chat(
        model=LLM_MODEL,

        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    # ============================================
    # FINAL ANSWER
    # ============================================

    print("\nFINAL ANSWER:\n")

    print(
        response["message"]["content"]
    )