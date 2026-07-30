"""
Gemini Gems-like implementation using Vertex AI RAG Engine.

This module provides a way to create custom AI assistants with:
- System prompt (defines behavior)
- Persistent file storage (RAG-style knowledge base via GCS)
- Natural language queries over your documents

Uses:
- google-genai SDK for generation (new, non-deprecated)
- vertexai.rag for corpus management (still required for RAG Engine)
"""

from pathlib import Path
from typing import Optional
import uuid
import warnings
import vertexai
from vertexai.preview import rag
from google import genai
from google.genai import types
from google.oauth2.service_account import Credentials
from google.cloud import storage
import json
from pathlib import Path
from pypdf import PdfReader, PdfWriter
import tempfile
import os


warnings.filterwarnings("ignore", message=".*deprecated.*")


class Gem:
    """A Gemini Gem - a custom AI assistant with persistent knowledge."""

    def __init__(
        self,
        name: str,
        system_prompt: str = "",
        model: str = "gemini-2.5-flash",
        service_account_file: Optional[str] = None,
        project: Optional[str] = None,
        location: str = "asia-south1",
        gcs_bucket: Optional[str] = None,
    ):
        """
        Initialize a Gem.

        Args:
            name: Display name for this gem (used for the RAG corpus)
            system_prompt: System instructions that define the gem's behavior
            model: Gemini model to use (default: gemini-2.0-flash-001)
            service_account_file: Path to service account JSON file
            project: Google Cloud project ID
            location: Google Cloud location (default: europe-west1)
            gcs_bucket: GCS bucket name for file uploads (created if not exists)
        """
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.project = project
        self.location = location
        self.service_account_file = service_account_file

        # Create credentials
        self.credentials = None
        if service_account_file:
            scopes = ["https://www.googleapis.com/auth/cloud-platform"]
            self.credentials = Credentials.from_service_account_file(
                service_account_file, scopes=scopes
            )

        # Initialize Vertex AI (for RAG corpus management)
        vertexai.init(
            project=project,
            location=location,
            credentials=self.credentials,
        )

        # Initialize google-genai client (for generation - new SDK)
        self.client = genai.Client(
            vertexai=True,
            project=project,
            location=location,
            credentials=self.credentials,
        )

        # Initialize GCS client
        self.storage_client = storage.Client(
            project=project,
            credentials=self.credentials,
        )

        # Setup GCS bucket
        self.bucket_name = gcs_bucket or f"{project}-rag-files"
        self._ensure_bucket()

        self.corpus = None
        self.corpus_name = None

    def _ensure_bucket(self):
        """Ensure GCS bucket exists, create if not."""
        try:
            self.bucket = self.storage_client.get_bucket(self.bucket_name)
            print(f"Using existing bucket: gs://{self.bucket_name}")
        except Exception:
            print(f"Creating bucket: gs://{self.bucket_name}")
            self.bucket = self.storage_client.create_bucket(
                self.bucket_name,
                location=self.location,
            )


    def create_corpus(self) -> str:
      """Create a new RAG corpus for this gem."""

      self.corpus = rag.create_corpus(
          display_name=self.name,
      )

      self.corpus_name = self.corpus.name
      print(f"Created corpus: {self.corpus_name}")
      return self.corpus_name

    def connect_corpus(self, corpus_name: str):
        """Connect to an existing RAG corpus."""
        self.corpus = rag.get_corpus(name=corpus_name)
        self.corpus_name = corpus_name
        print(f"Connected to corpus: {self.corpus_name}") 

    def upload_file(
    self,
    file_path: str,
    root_dir: str | None = None,
    display_name: Optional[str] = None,
    tags: list[str] | None = None,
    ):
      if not self.corpus_name:
         raise ValueError("No corpus connected.")

      path = Path(file_path)
      if not path.exists():
          raise FileNotFoundError(file_path)

      if root_dir:
        root_dir = Path(root_dir)
        file_path_obj = Path(file_path)

        relative_path = os.path.relpath(file_path_obj, root_dir)

        rel_dir = os.path.dirname(relative_path)
        filename = os.path.basename(relative_path)

        uuid_prefix = uuid.uuid4().hex[:8]

        new_filename = f"{uuid_prefix}_{filename}"

        if rel_dir:
            new_relative_path = f"{rel_dir}/{new_filename}"
        else:
            new_relative_path = new_filename

        gcs_path = f"rag/{self.name}/{root_dir.name}/{new_relative_path}"

      else: 
        gcs_path = f"rag/{self.name}/{uuid.uuid4().hex[:8]}_{path.name}"

      blob_name = gcs_path
 
      blob = self.bucket.blob(blob_name)

      blob.metadata = {
          "tags": ",".join(tags) if tags else ""
      } 

      blob.upload_from_filename(str(path))
      blob.patch()

      original_gcs_uri = f"gs://{self.bucket_name}/{blob_name}"
      print(f"Uploaded file: {original_gcs_uri}")
      print("Importing file in rag using Document AI Layout Parser...")

      from vertexai.preview.rag import LayoutParserConfig

      parser = LayoutParserConfig(
          processor_name="projects/820500137066/locations/us/processors/266bed3f8fdc15e9",
      )

      rag.import_files(
         corpus_name=self.corpus_name,
         paths=[original_gcs_uri],
         layout_parser=parser,
         transformation_config=rag.TransformationConfig(
            chunking_config=rag.ChunkingConfig(
            chunk_size=512,
            chunk_overlap=100,
         )
        ),
       )

      print("Import completed.")
 
      print("Linking GCS file to RAG file id...")

      rag_files = list(rag.list_files(corpus_name=self.corpus_name))

      rag_file = None
      filename = Path(blob_name).name

      for f in rag_files:
          if f.display_name == filename:
             rag_file = f
             break

      if not rag_file:
        print("WARNING: Could not find RAG file for", filename)
      else:
        meta = blob.metadata or {}

        if tags:
          meta["tags"] = ",".join(tags)

        meta["rag-file-id"] = rag_file.name

        blob.metadata = meta
        blob.patch()
        
        print("Linked to RAG file:", rag_file.name)
 
      return None, original_gcs_uri

    
    def find_gcs_files_by_tags(self, tags: list[str]) -> list[str]:
      if not tags:
          return []

      matched = []

      blobs = self.storage_client.list_blobs(
        self.bucket_name,
        prefix=f"rag/{self.name}/",
      )

      for blob in blobs:
          metadata = blob.metadata or {}

          tag_string =  metadata.get("tags")
          rag_file_id = metadata.get("rag-file-id")

          if not tag_string or not rag_file_id:
              continue

          if not rag_file_id.startswith(self.corpus_name):
              continue

          blob_tags = {t.strip() for t in tag_string.split(",") if t.strip()}

          if all(tag in blob_tags for tag in tags):
              matched.append(f"gs://{self.bucket_name}/{blob.name}")

      print(f"DEBUG: {len(matched)} files matched tag filter (after corpus filter)")

      return matched

    def extract_rag_file_ids_from_gcs_uris(self, gcs_uris: list[str]) -> list[str]:
       """
       Given GCS URIs, read blob metadata and extract SHORT rag file IDs.
        """
       rag_file_ids = []
       
       for gcs_uri in gcs_uris:
          bucket, path = gcs_uri.replace("gs://", "").split("/", 1)
          blob = self.storage_client.bucket(bucket).blob(path)
          blob.reload()

          rag_file_id = (blob.metadata or {}).get("rag-file-id")
          print("Using RAG file id:", rag_file_id)

          if not rag_file_id:
             continue

          short_id = rag_file_id.split("/")[-1]
          rag_file_ids.append(short_id)

       return rag_file_ids
    
    def _count_tokens(self, text: str) -> int:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=text,
        )

        if not response.usage_metadata:
            return 0

        return response.usage_metadata.prompt_token_count

    def ask(
    self,
    question: str,
    system_prompt: Optional[str] = None,
    top_k: int = 10,
    tag: list[str] | None = None,
    folder=None,
    max_score: float = 0.40
    ):
      if not self.corpus_name:
          raise ValueError("No corpus connected.")

      prompt = system_prompt or self.system_prompt

      gcs_uris = None

      if tag:
            print("DEBUG: Resolving tags via GCS...")
            tag_uris = set(self.find_gcs_files_by_tags(tag))
      else:
            tag_uris = None

      if folder:
            print("DEBUG: Resolving folder via GCS...")
            folder_uris = set(self.find_gcs_files_by_folder(folder))
      else:
            folder_uris = None

      if tag_uris is not None and folder_uris is not None:
            gcs_uris = list(tag_uris & folder_uris)
            print(f"DEBUG: {len(gcs_uris)} files after tag+folder intersection")
      elif tag_uris is not None:
            gcs_uris = list(tag_uris)
      elif folder_uris is not None:
            gcs_uris = list(folder_uris)

      if gcs_uris is not None:
            if not gcs_uris:
                raise RuntimeError("No files match the given tag/folder filters")

            rag_file_ids = self.extract_rag_file_ids_from_gcs_uris(gcs_uris)

            if not rag_file_ids:
                raise RuntimeError("Matching GCS files exist but are not indexed in RAG")

            print(f"DEBUG: Using {len(rag_file_ids)} rag files for retrieval")

            rag_resources = [
                rag.RagResource(
                    rag_corpus=self.corpus_name,
                    rag_file_ids=rag_file_ids,
                )
            ]
      else:
            rag_resources = [
                rag.RagResource(rag_corpus=self.corpus_name)
            ]

      retrieval = rag.retrieval_query(
          rag_resources=rag_resources,
          text=question,
          rag_retrieval_config=rag.RagRetrievalConfig(
              top_k=top_k,
          ),
      )

      retrieved_contexts = retrieval.contexts.contexts
      print("DEBUG: Retrieved contexts count:", len(retrieved_contexts))

      filtered = []

      for ctx in retrieved_contexts:
        score = None

        if hasattr(ctx, "score") and ctx.score is not None:
            score = float(ctx.score)
        elif hasattr(ctx, "distance") and ctx.distance is not None:
            score = 1.0 / (1.0 + float(ctx.distance))

        if score is not None and score <= max_score:
            filtered.append(ctx)

      print(f"DEBUG: Kept {len(filtered)} chunks after max_score={max_score} filtering")

      if not retrieved_contexts:
        return {
            "answer": "No sufficiently relevant information found in the sources. <IDONTKNOW />",
            "evidence": []
        }


      retrieved_contexts = filtered
      evidence = []
      context_blocks = []

      for idx, ctx in enumerate(retrieved_contexts, start=1):
          text = ctx.text.strip()

          source_uri = getattr(ctx, "source_uri", None)
          source_display = getattr(ctx, "source_display_name", None)

          # Extract filename from URI if present
          if source_uri and source_uri.startswith("gs://"):
                file_name = source_uri.split("/")[-1]
          else:
                file_name = source_display or "unknown"

          file_ref = source_display or source_uri or "unknown"

          if isinstance(file_ref, str) and file_ref.startswith("gs://"):
              file_name = file_ref.split("/")[-1]
          else:
              file_name = str(file_ref)
 
      
          page = None

          
          if hasattr(ctx, "chunk") and ctx.chunk and hasattr(ctx.chunk, "page_span"):
           page = ctx.chunk.page_span.first_page

          score = None

          if hasattr(ctx, "score") and ctx.score is not None:
            score = float(ctx.score)
          elif hasattr(ctx, "distance") and ctx.distance is not None:
            score = float(1.0 / (1.0 + ctx.distance))

          evidence.append({
              "rank": idx,
              "file": file_name,
              "gcs_uri": source_uri,
              "page": page,
              "chunk": text,
              "score": score,
          })

          context_blocks.append(f"[Chunk {idx}]\n{text}")
      
      final_prompt = f"""
        {prompt}

        Use the following context to answer the question.

        {chr(10).join(context_blocks)}

        Question:
        {question}
        """.strip()

      response = self.client.models.generate_content(
        model=self.model,
        contents=final_prompt,
      )
    
      if response.usage_metadata:
            total_input_tokens = response.usage_metadata.prompt_token_count
            output_tokens = response.usage_metadata.candidates_token_count
            total_tokens = response.usage_metadata.total_token_count
      else:
            total_input_tokens = output_tokens = total_tokens = 0

      input_prompt_tokens = total_input_tokens

      return {
          "answer": response.text.strip(),
          "evidence": evidence,
          "tokens": {
             "input_prompt_tokens": input_prompt_tokens,
             "output_tokens": output_tokens,
             "total_tokens": total_tokens,
            }
      }

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
    ) -> list:
        """
        Retrieve relevant chunks without generating a response.

        Args:
            query: The query to search for
            top_k: Number of results to return

        Returns:
            List of relevant contexts
        """
        if not self.corpus_name:
            raise ValueError("No corpus connected.")

        response = rag.retrieval_query(
            rag_resources=[rag.RagResource(rag_corpus=self.corpus_name)],
            text=query,
            rag_retrieval_config=rag.RagRetrievalConfig(top_k=top_k),
        )
        return response.contexts.contexts

    def list_files(self) -> list:
        """List all the files in the corpus."""
        if not self.corpus_name:
            raise ValueError("No corpus connected")

        files = list(rag.list_files(corpus_name=self.corpus_name))
        return files

    def delete_corpus(self):
        """Delete the RAG corpus."""
        if not self.corpus_name:
            raise ValueError("No corpus connected")

        rag.delete_corpus(name=self.corpus_name)
        print(f"Deleted corpus: {self.corpus_name}")
        self.corpus = None
        self.corpus_name = None 

    def _parse_gcs_uri(self, gcs_uri: str):
        if not gcs_uri.startswith("gs://"):
            raise ValueError("Invalid GCS URI")

        path = gcs_uri[5:]  # remove gs://
        bucket_name, blob_path = path.split("/", 1)
        return bucket_name, blob_path
    
    def add_tags_to_gcs_uri(self, gcs_uri: str, tags: list[str]):
        bucket_name, blob_path = self._parse_gcs_uri(gcs_uri)

        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)

        if not blob.exists():
            raise RuntimeError("GCS object does not exist")

        blob.reload()

        metadata = blob.metadata or {}
        existing_tags = metadata.get("tags", "")

        existing_set = set(t.strip() for t in existing_tags.split(",") if t.strip())
        new_set = set(tags)

        final_tags = existing_set.union(new_set)

        metadata["tags"] = ",".join(sorted(final_tags))

        blob.metadata = metadata
        blob.patch()

        print("Tags after add:", metadata["tags"])

    def remove_tags_from_gcs_uri(self, gcs_uri: str, tags: list[str]):
        bucket_name, blob_path = self._parse_gcs_uri(gcs_uri)

        bucket = self.storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)

        if not blob.exists():
            raise RuntimeError("GCS object does not exist")

        blob.reload()

        metadata = blob.metadata or {}
        existing_tags = metadata.get("tags", "")

        existing_set = set(t.strip() for t in existing_tags.split(",") if t.strip())
        remove_set = set(tags)

        final_tags = existing_set - remove_set

        metadata["tags"] = ",".join(sorted(final_tags))

        blob.metadata = metadata
        blob.patch()

        print("Tags after remove:", metadata["tags"])

    def list_tags_of_gcs_uri(self, gcs_uri: str) -> list[str]:
        """
        List all tags attached to a GCS file via metadata.

        Example:
        gs://bucket/path/file.pdf
        """

        if not gcs_uri.startswith("gs://"):
            raise ValueError("Invalid GCS URI")

        
        path = gcs_uri[5:]  # remove gs://
        bucket_name, blob_path = path.split("/", 1)

        client = self.storage_client
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_path)

        if not blob.exists():
            raise RuntimeError(f"GCS object not found: {gcs_uri}")

        blob.reload()

        metadata = blob.metadata or {}
        tags_str = metadata.get("tags", "")

        if not tags_str.strip():
            return []

        tags = [t.strip() for t in tags_str.split(",") if t.strip()]
        return tags
    
    def find_gcs_files_by_folder(self, folder: str) -> list[str]:
        """
        Returns list of GCS URIs under:
        rag/<knowledge-base>/<folder>/**
        """
        prefix = f"rag/{self.name}/{folder.strip('/')}/"

        print(f"DEBUG: Scanning GCS prefix: {prefix}")

        blobs = self.bucket.list_blobs(prefix=prefix)

        matched = []

        for blob in blobs:
            if blob.name.endswith("/"):
                continue

            matched.append(f"gs://{self.bucket_name}/{blob.name}")

        return matched







def list_corpora(
    service_account_file: Optional[str] = None,
    project: Optional[str] = None,
    location: str = "asia-south1",
) -> list:
    """List all RAG corpora."""
    if service_account_file:
        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        credentials = Credentials.from_service_account_file(
            service_account_file, scopes=scopes
        )
        vertexai.init(project=project, location=location, credentials=credentials)
    else:
        vertexai.init(project=project, location=location)  

    return list(rag.list_corpora())

if __name__ == "__main__":
    print("Gemini Gems-like Implementation (Vertex AI RAG Engine + GCS)")
    print("=" * 60)
    print()
    print("Example usage:")
    print(
        """
    from gem import Gem

    # Create a new gem with service account
    gem = Gem(
        name="my-assistant",
        system_prompt="You are a helpful assistant...",
        service_account_file="service-account.json",
        project="my-project-id",
        location="asia-south1",
    )

    # Create corpus and upload files (via GCS)
    gem.create_corpus()
    gem.upload_file("document.pdf")

    # Ask questions (uses new google-genai SDK)
    answer = gem.ask("What is the main topic of the documents?")
    print(answer)
    """
    )
