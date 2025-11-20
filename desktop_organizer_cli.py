import argparse
import glob
import os
import shutil
import sys
import json
import ast
from dotenv import load_dotenv
from collections import Counter
from tqdm.auto import tqdm

import numpy as np
import pandas as pd
from langchain_community.document_loaders.pdf import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

load_dotenv(dotenv_path='config/.env')

def discover_pdfs(input_dir):
    pattern = os.path.join(input_dir, "*.pdf")
    files = sorted(glob.glob(pattern))
    return files


def load_documents(pdf_paths):
    all_docs = []
    for p in tqdm(pdf_paths, desc="Loading PDFs"):
        try:
            loader = PyMuPDFLoader(p)
            docs = loader.load()
            abs_path = os.path.abspath(p)
            for i, d in enumerate(docs):
                if d.metadata is None:
                    d.metadata = {}
                d.metadata["source_file"] = abs_path
                d.metadata["page_number"] = i + 1
            all_docs.extend(docs)
        except Exception as e:
            print(f"Warning: failed to load {p}: {e}", file=sys.stderr)
    return all_docs


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    return chunks


def embed_texts(texts, model_name="all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True)
    return embeddings


def build_dataframe(chunks, embeddings):
    texts = [c.page_content for c in chunks]
    source_files = [c.metadata.get("source_file") for c in chunks]
    page_numbers = [c.metadata.get("page_number") for c in chunks]

    df = pd.DataFrame({
        "text": texts,
        "embedding": embeddings.tolist(),
        "source_file": source_files,
        "page_number": page_numbers,
    })
    return df


def cluster_embeddings(df, n_clusters=5, random_state=42):
    X = np.array(df["embedding"].tolist())
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = kmeans.fit_predict(X)
    df["cluster"] = labels
    return df


def map_file_to_dominant_cluster(df):
    agg = df.groupby("source_file")["cluster"].agg(lambda x: Counter(x).most_common(1)[0][0])
    return agg.to_dict()

def generate_cluster_folder_names(file_cluster_map, llm_model="gpt-4o-mini"):
    prompt_template = ChatPromptTemplate.from_template("""
    You are an expert at classifying research papers into academic domains.

    I will give you a Python dictionary in the form filename: cluster_id

    Your tasks:
    1. Group the filenames by their cluster_id.
    2. Infer the most appropriate academic domain for each cluster by analyzing only the filenames
    (e.g., biotechnology, quantum_computing, artificial_intelligence, supply_chain_management, economics, etc.).
    3. Assign a folder name for each cluster using the format:
    "<domain>_research_papers"
    - all lowercase
    - words separated by underscores
    - domain must be precise, academic, and not generic ("miscellaneous", "others", etc. should be avoided).

    Output rules:
    - Output must be a valid **JSON object** only, nothing else.
    - Keys = cluster_id as strings ("0", "1", ...).
    - Values = folder_name (string).

    Now process the following dictionary:

    {file_cluster_map}
    """)

    llm = ChatOpenAI(model=llm_model, temperature=0, openai_api_key = os.getenv("OPENAI_API_KEY"))
    prompt = prompt_template.format(file_cluster_map=file_cluster_map)

    response = llm.invoke([{"role": "user", "content": prompt}])
    text = response.content.strip()

    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[len("json"):].strip()
        elif text.startswith("python"):
            text = text[len("python"):].strip()
    elif text.startswith("json"):
        text = text[len("json"):].strip()

    try:
        folder_map = json.loads(text)
    except json.JSONDecodeError:
        try:
            folder_map = ast.literal_eval(text)
        except Exception:
            raise ValueError(f"LLM did not return valid JSON or dict: {text}")
    
    return {int(k): v for k, v in folder_map.items()}

def create_move_plan(file_cluster_map, output_dir, cluster_folder_map=None):
    plan = []
    for source_file, cluster in file_cluster_map.items():
        if cluster_folder_map and cluster in cluster_folder_map:
            folder_name = cluster_folder_map[cluster]
        else:
            folder_name = f"cluster_{cluster}"
        dest_folder = os.path.join(output_dir, folder_name)
        dest_path = os.path.join(dest_folder, os.path.basename(source_file))
        plan.append({
            "source": source_file,
            "cluster": int(cluster),
            "dest_folder": dest_folder,
            "dest_path": dest_path,
        })
    return plan


def execute_move_plan(plan, dry_run=True, move=False, logger_path=None):
    os.makedirs(os.path.dirname(logger_path), exist_ok=True) if logger_path else None
    entries = []
    for entry in plan:
        src = entry["source"]
        dest_folder = entry["dest_folder"]
        dest_path = entry["dest_path"]
        os.makedirs(dest_folder, exist_ok=True)
        if not os.path.exists(src):
            print(f"Warning: source not found: {src}")
            status = "missing"
        else:
            if dry_run:
                print(f"DRY RUN: would copy {src} -> {dest_path}")
                status = "dry_run"
            else:
                try:
                    if move:
                        shutil.move(src, dest_path)
                    else:
                        shutil.copy2(src, dest_path)
                    status = "copied" if not move else "moved"
                except Exception as e:
                    print(f"Error copying {src} -> {dest_path}: {e}")
                    status = f"error: {e}"
        row = {
            "source": src,
            "dest_path": dest_path,
            "status": status,
        }
        entries.append(row)

    if logger_path:
        df_log = pd.DataFrame(entries)
        df_log.to_csv(logger_path, index=False)
    return entries


def parse_args():
    parser = argparse.ArgumentParser(description="Desktop Organizer CLI - organize research PDFs by topic clusters")
    parser.add_argument("input_dir", help="Path to folder containing PDFs")
    parser.add_argument("--output_dir", default="clustered_papers", help="Where to place organized folders")
    parser.add_argument("--num_clusters", type=int, default=4, help="Number of clusters for KMeans")
    parser.add_argument("--chunk_size", type=int, default=500, help="Chunk size (characters) for text splitter")
    parser.add_argument("--chunk_overlap", type=int, default=50, help="Chunk overlap (characters) for text splitter")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformer model name")
    parser.add_argument("--llm_folders", action="store_true", help="Use an LLM to generate academic folder names instead of cluster_<id>")
    parser.add_argument("--llm_model", default="gpt-4o-mini", help="LLM model name (default: gpt-4o-mini)")
    parser.add_argument("--dry_run", action="store_true", help="Shows execution plan")
    parser.add_argument("--move", action="store_true", help="Copying files")
    parser.add_argument("--log", default="logs/move_log.csv", help="Where to write the move log CSV")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for KMeans")
    return parser.parse_args()


def main():
    args = parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    n_clusters = args.num_clusters

    print("Starting Desktop Organizer CLI")
    print(f"Input dir: {input_dir}")
    print(f"Output dir: {output_dir}")

    pdf_paths = discover_pdfs(input_dir)
    if not pdf_paths:
        print("No PDFs found in the input directory. Exiting.")
        sys.exit(1)

    documents = load_documents(pdf_paths)

    chunks = split_documents(documents, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    texts = [c.page_content for c in chunks]
    print(f"Embedding {len(texts)} text chunks using model {args.model}...")
    embeddings = embed_texts(texts, model_name=args.model)

    df = build_dataframe(chunks, embeddings)
    print(f"Built DataFrame with {len(df)} rows (chunks)")

    print(f"Clustering into {n_clusters} clusters...")
    df = cluster_embeddings(df, n_clusters=n_clusters, random_state=args.seed)

    file_cluster_map = map_file_to_dominant_cluster(df)
    print(f"Mapped {len(file_cluster_map)} files to clusters")

    cluster_folder_map = None
    if args.llm_folders:
        print("Using LLM to generate folder names...")
        cluster_folder_map = generate_cluster_folder_names(file_cluster_map, llm_model=args.llm_model)
        print("Cluster folder mapping:", cluster_folder_map)

    plan = create_move_plan(file_cluster_map, output_dir, cluster_folder_map)

    logger_path = args.log
    entries = execute_move_plan(plan, dry_run=args.dry_run, move=args.move, logger_path=logger_path)

    if args.dry_run:
        print("Dry-run completed. No files were moved or copied.")
    else:
        if args.move:
            print("Move operations completed. Files have been moved into their cluster folders.")
        else:
            print("Copy operations completed. Files have been copied into their cluster folders.")

    print(f"Move log written to: {logger_path}")
    print("All done.")


if __name__ == "__main__":
    main()
