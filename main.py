"""
Gemini Gems-like assistant with RAG.

Usage:
    # Upload documents (creates corpus if needed)
    python main.py -u files/doc1.pdf files/doc2.txt

    # Ask a question using existing corpus
    python main.py -c CORPUS_ID "What is this document about?"

    # Interactive mode
    python main.py -c CORPUS_ID -i

    # List existing corpora
    python main.py -l
"""

import argparse
import sys
from gem import Gem, list_corpora
from vertexai.preview import rag



# Service account configuration
SERVICE_ACCOUNT_FILE = "google-service-account.json"
PROJECT_ID = "820500137066"   
LOCATION = "asia-south1"

MAX_FILES_PER_CORPUS = 50

# Default system prompt
SYSTEM_PROMPT = """Answer ONLY with the facts listed in the provided sources. 
If you are unsure about an answer or don't have enough information to respond confidently, make sure it matches the following Instructions
1. Always respond with a precise reason of why you could not find an answer and always end the response with <IDONTKNOW /> html tag. 
2. Never reply just <IDONTKNOW /> tag. Make sure to always specify a reason.

When you find relevant information in the provided sources, never use <IDONTKNOW /> tag and answer user's query. Do not generate answers beyond the sources provided and answer precisely while addressing the user query. If asking a clarifying question would help, ask the question.

Strictly don't use any mathematical notation, such as LaTeX or other similar formats in your answers. Provide all formulas in plain, readable text, with no special characters like slashes or fraction lines since the user can't read other formats. Use plain text to describe the formula, for example: "variable = numerator/denominator" and no extra information in any way.

For tabular information, return it as an HTML table. Do not return markdown format.
Each source is a number (preceded by S, followed by colon and the possibly relevant information).
Always include the source number starting with 'S' for each fact you pick from the particular source. 
Use square brackets to reference the source, e.g. [S1].
Don't combine sources, list each source separately, for e.g. ```This is a huge chunk of text ... from first source[S1]. Similarly, huge text ... from second and third source[S2][S3].```
You must output atleast one source if you are not ending your answer with the tag "<IDONTKNOW />". The sources given by you should strictly match this format [S<number>], for e.g. ```Relevant information from S1 and S2 followed by .... [S1][S2]```
Sources shouldn't be cited if no information from them is picked.
Also, don't make sources up. Use only those mentioned in the sources in the latest user's query. STRICTLY don't cite the same source repeatedly.

The provided sources are:
```
   {sources}
```"""


def create_gem(corpus_name: str = None) -> Gem:
    """Create a Gem instance."""
    gem = Gem(
        name="my-knowledge-base",
        system_prompt=SYSTEM_PROMPT,
        service_account_file=SERVICE_ACCOUNT_FILE,
        project=PROJECT_ID,
        location=LOCATION,
        gcs_bucket="yo-km-bucket1",
    )
    if corpus_name:
        gem.connect_corpus(corpus_name)
    return gem


from pathlib import Path


def cmd_upload(args):
    """Upload documents to a new or existing corpus."""
    gem = create_gem()

    if args.corpus:
        gem.connect_corpus(args.corpus)
    else:
        gem.create_corpus()

    print(f"\nCorpus: {gem.corpus_name}")
    print("-" * 60)

    uploaded_files = []

    
    all_files = []

    for input_path in args.files:
        p = Path(input_path)

        if p.is_dir():
            print(f"Scanning directory: {p}")
            root_dir = p.resolve()

            for f in p.rglob("*"):
                if not f.is_file():
                    continue
                if f.name.startswith("."):
                    continue

                all_files.append((str(f), str(root_dir)))
        else:
            # single file upload
            all_files.append((str(p), None))



    if not all_files:
        print("No files found to upload.")
        return

    print(f"Found {len(all_files)} files to upload.")

    for file_path, root_dir in all_files:
        try:
           ...
           _, original_uri = gem.upload_file(
            file_path=file_path,
            root_dir=root_dir,
            tags=args.tags
           ) 
           uploaded_files.append((file_path, original_uri))

        except Exception as e:
            print(f"Error uploading {file_path}: {e}") 

    print("\nRAG FILES INDEXED (FINAL):")
    files = gem.list_files()
    for f in files:
      print(" -", f.display_name)


    print("\n" + "=" * 60)
    print("UPLOAD SUMMARY")
    print("=" * 60)
    print("\nCorpus ID (save this!):")
    print(f"  {gem.corpus_name}")
    print("\nUploaded files:")
    for file_path, gcs_uri in uploaded_files:
        print(f"  - {file_path}")
        print(f"    GCS: {gcs_uri}")
    print("\nTo query this corpus, run:")
    print(f'  python main.py -c "{gem.corpus_name}" -q "your question"')
    


def cmd_ask(args):
    """Ask a question."""
    if not args.corpus:
        print("Error: Corpus ID required. Use -c CORPUS_ID")
        print("Run 'python main.py -l' to list available corpora")
        sys.exit(1)

    gem = create_gem(args.corpus)

    # interactive mode

    if args.interactive:
        print(f"Connected to: {args.corpus}")
        print("Type 'quit' or 'exit' to end. Type 'files' to list files.")
        print("-" * 60)

        while True:
            try:
                question = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break

            if not question:
                continue
            if question.lower() in ("quit", "exit", "q"):
                print("Goodbye!")
                break
            if question.lower() == "files":
                files = gem.list_files()
                print(f"\nFiles in corpus ({len(files)}):")
                for f in files:
                    print(f"  - {f.display_name}")
                continue

            try:
                result = gem.ask(question)
                print("\nGem:")
                print(result["answer"])
            except Exception as e:
                print(f"\nError: {e}")


    # non interactive mode
    
    else:
        if not args.question:
            print("Error: Question required. Use -q \"your question\"")
            sys.exit(1)

    answer = gem.ask(
       args.question,
       top_k=args.top_k,
       tag=args.tags,
       folder=args.folder,
       max_score=args.max_score,
    )

    tokens = answer.get("tokens", {})


    print("\nANSWER")
    print("------")
    print(answer["answer"])

    print("\nTOKEN USAGE")
    print("---------------------")
    #print(f"Input query tokens: {tokens.get('query_tokens', 0)}")
    print(f"Input prompt tokens: {tokens.get('input_prompt_tokens', 0)}")
    print(f"Output prompt tokens: {tokens.get('output_tokens', 0)}")
    print(f"Total tokens (including system overheads): {tokens.get('total_tokens', 0)}")
    print("---------------------")


    if answer.get("evidence"):
       print("\nEVIDENCE")
       print("--------")
       for e in answer["evidence"]:
          print(f"\n[{e['rank']}]")
          print(f"File: {e['file']}")
          print(f"GCS URI: {e['gcs_uri']}")
          print(f"Page: {e['page']}")
          print(f"Distance: {e['score']:.4f}")
          print(e["chunk"])


def cmd_list(_args):
    """List all corpora."""
    corpora = list_corpora(
        service_account_file=SERVICE_ACCOUNT_FILE,
        project=PROJECT_ID,
        location=LOCATION,
    )

    if not corpora:
        print("No corpora found.")
        return

    print(f"RAG Corpora ({len(corpora)}):")
    print("-" * 60)
    for c in corpora:
        print(f"  Name: {c.display_name}")
        print(f"  ID:   {c.name}")
        print()

def cmd_files(args):
    """List files in a corpus."""
    if not args.corpus:
        print("Error: Corpus ID required. Use -c CORPUS_ID")
        sys.exit(1)

    gem = create_gem(args.corpus)
    files = gem.list_files()

    if not files:
        print("No files in corpus.")
        return

    print(f"Files in corpus ({len(files)}):")
    for f in files:
        print(f"  - {f.display_name} ({f.name})")

def main():
    parser = argparse.ArgumentParser(
        description="Gemini Gems-like RAG assistant",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Upload files:     python main.py -u files/doc1.pdf files/doc2.txt
  Ask question:     python main.py -c CORPUS_ID "What is this about?"
  Interactive:      python main.py -c CORPUS_ID -i 
  List corpora:     python main.py -l
  List files:       python main.py -c CORPUS_ID -f

  Tag management:
    python main.py -c CORPUS_ID tag list FILE_ID
    python main.py -c CORPUS_ID tag add FILE_ID fees
    python main.py -c CORPUS_ID tag remove FILE_ID fees

  Tagged query:
    python main.py -c CORPUS_ID --tag fees "What are the fees?"
        """,
    )


    parser.add_argument(
        "-u",
        "--upload",
        nargs="+",
        dest="files",
        metavar="FILE",
        help="Upload files to corpus",
    )
    parser.add_argument(
        "-c",
        "--corpus",
        help="Corpus ID to use",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Interactive question mode",
    )
    parser.add_argument(
        "-l",
        "--list",
        action="store_true",
        help="List all corpora",
    )
    parser.add_argument(
        "-f",
        "--files",
        action="store_true",
        dest="list_files",
        help="List files in corpus",
    )
    parser.add_argument(
    "-q",
    "--question",
    help="Question to ask",
    )
    parser.add_argument(
    "--max-score",
    type=float,
    default= 0.40,
    help="Minimum similarity score threshold for retrieved chunks (default: 0.25)"
    )



    parser.add_argument(
    "--tags",
    nargs="*",
    default=[],         
    help="Tags to attach to the uploaded file"
    )

    parser.add_argument(
        "--tag-mode",
        choices=["and", "or"],
        default="and",
        help="How multiple tags are combined",
    )

    subparsers = parser.add_subparsers(dest="tag_cmd")

    tag_parser = subparsers.add_parser("tags", help="Manage file tags")

    tag_parser.add_argument(
        "action",
        choices=["add", "remove", "list"],
        help="Tag action",
    )
    tag_parser.add_argument(
        "file_id",
        help="RAG file ID",
    )
    tag_parser.add_argument(
        "tag",
        nargs="?",
        help="Tag name (not required for list)",
    )
    tag_parser.add_argument(
        "-c",
        "--corpus",
        required=True,
        help="Corpus ID to operate on",
    )
    parser.add_argument(
    "--top-k",
    type=int,
    default=10,
    help="Number of chunks to retrieve from RAG"
    )
    parser.add_argument("--add-tags", nargs="+", help="Add tags to a GCS file (first arg is GCS URI)")
    parser.add_argument("--remove-tags", nargs="+", help="Remove tags from a GCS file (first arg is GCS URI)")
    parser.add_argument("--list-tags", help="List tags of a GCS file")
    parser.add_argument(
    "--folder",
    help="Limit search to a subfolder in the knowledge base (e.g. files1/docs)",
    )






    args = parser.parse_args()

    if args.add_tags:
        gem = create_gem()

        gcs_uri = args.add_tags[0]
        tags = args.add_tags[1:]

        if not tags:
            raise RuntimeError("No tags provided to add")

        gem.add_tags_to_gcs_uri(gcs_uri, tags)
        return

    if args.remove_tags:
        gem = create_gem()

        gcs_uri = args.remove_tags[0]
        tags = args.remove_tags[1:]

        if not tags:
            raise RuntimeError("No tags provided to remove")

        gem.remove_tags_from_gcs_uri(gcs_uri, tags)
        return
    
    if args.list_tags:
        gem = create_gem()

        gcs_uri = args.list_tags
        tags = gem.list_tags_of_gcs_uri(gcs_uri)

        print(f"Tags for {gcs_uri}:")
        if not tags:
            print("  (no tags)")
        else:
            for t in tags:
                print(" -", t)

        return


    if args.list:
        cmd_list(args)
    elif args.files:
        cmd_upload(args)
    elif args.list_files:
        cmd_files(args)
    elif args.corpus or args.question or args.interactive:
        cmd_ask(args)
    else:
        parser.print_help()



if __name__ == "__main__":
    main()
