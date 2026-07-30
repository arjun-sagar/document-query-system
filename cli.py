#!/usr/bin/env python3
"""
CLI for Gemini Gems-like assistant.

Usage:
    # With API key 
    export GEMINI_API_KEY="your-key"
    python cli.py create "my-gem" --files doc1.pdf doc2.txt

    # With service account (Vertex AI)
    python cli.py --sa-file creds.json --project my-project create "my-gem"

    # List existing stores
    python cli.py list

    # Ask a question
    python cli.py ask "fileSearchStores/xxx" "What is this about?"

    # Interactive chat mode
    python cli.py chat "fileSearchStores/xxx"
"""

import argparse
import sys

from gem import Gem, list_stores


def get_auth_kwargs(args):
    """Extract authentication kwargs from args."""
    return {
        "service_account_file": getattr(args, "sa_file", None),
        "project": getattr(args, "project", None),
        "location": getattr(args, "location", None),
    }


def cmd_create(args):
    """Create a new gem with files."""
    gem = Gem(
        name=args.name,
        system_prompt=args.system_prompt or "",
        **get_auth_kwargs(args),
    )
    gem.create_store()

    if args.files:
        for f in args.files:
            gem.upload_file(f)

    if args.directory:
        extensions = args.extensions.split(",") if args.extensions else None
        gem.upload_directory(args.directory, extensions=extensions)

    print()
    print(f"Store created: {gem.store_name}")
    print("Save this store name to reconnect later!")


def cmd_list(args):
    """List all stores."""
    stores = list_stores(**get_auth_kwargs(args))
    if not stores:
        print("No stores found.")
        return

    print("File Search Stores:")
    print("-" * 60)
    for store in stores:
        print(f"  Name: {store.name}")
        print(f"  Display: {store.display_name}")
        print()


def cmd_upload(args):
    """Upload files to an existing store."""
    gem = Gem(name="temp", **get_auth_kwargs(args))
    gem.connect_store(args.store)

    if args.files:
        for f in args.files:
            gem.upload_file(f)

    if args.directory:
        extensions = args.extensions.split(",") if args.extensions else None
        gem.upload_directory(args.directory, extensions=extensions)

    print("Upload complete!")


def cmd_ask(args):
    """Ask a single question."""
    gem = Gem(
        name="temp",
        system_prompt=args.system_prompt or "",
        **get_auth_kwargs(args),
    )
    gem.connect_store(args.store)

    if args.citations:
        answer, grounding = gem.ask_with_citations(args.question)
        print(answer)
        if grounding:
            print()
            print("--- Citations ---")
            print(grounding)
    else:
        answer = gem.ask(args.question)
        print(answer)


def cmd_chat(args):
    """Interactive chat mode."""
    gem = Gem(
        name="temp",
        system_prompt=args.system_prompt or "",
        **get_auth_kwargs(args),
    )
    gem.connect_store(args.store)

    print(f"Connected to: {args.store}")
    print("Type 'quit' or 'exit' to end the session.")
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

        try:
            answer = gem.ask(question)
            print(f"\nGem: {answer}")
        except Exception as e:
            print(f"\nError: {e}")


def cmd_delete(args):
    """Delete a store."""
    gem = Gem(name="temp", **get_auth_kwargs(args))
    gem.connect_store(args.store)

    if not args.force:
        confirm = input(f"Delete {args.store}? [y/N]: ").strip().lower()
        if confirm != "y":
            print("Cancelled.")
            return

    gem.delete_store(force=True)
    print("Store deleted.")


def cmd_files(args):
    """List files in a store."""
    gem = Gem(name="temp", **get_auth_kwargs(args))
    gem.connect_store(args.store)

    files = gem.list_files()
    if not files:
        print("No files in store.")
        return

    print("Files:")
    for f in files:
        print(f"  - {f}")


def main():
    parser = argparse.ArgumentParser(
        description="Gemini Gems-like CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Global auth options
    parser.add_argument(
        "--sa-file",
        help="Service account JSON file (for Vertex AI)",
    )
    parser.add_argument(
        "--project",
        help="Google Cloud project ID (for Vertex AI)",
    )
    parser.add_argument(
        "--location",
        default="us-central1",
        help="Google Cloud location (default: us-central1)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # create
    p_create = subparsers.add_parser("create", help="Create a new gem")
    p_create.add_argument("name", help="Name for the gem")
    p_create.add_argument("--files", "-f", nargs="+", help="Files to upload")
    p_create.add_argument("--directory", "-d", help="Directory to upload")
    p_create.add_argument("--extensions", "-e", help="Extensions to include (comma-separated)")
    p_create.add_argument("--system-prompt", "-s", help="System prompt")
    p_create.set_defaults(func=cmd_create)

    # list
    p_list = subparsers.add_parser("list", help="List all stores")
    p_list.set_defaults(func=cmd_list)

    # upload
    p_upload = subparsers.add_parser("upload", help="Upload files to existing store")
    p_upload.add_argument("store", help="Store name")
    p_upload.add_argument("--files", "-f", nargs="+", help="Files to upload")
    p_upload.add_argument("--directory", "-d", help="Directory to upload")
    p_upload.add_argument("--extensions", "-e", help="Extensions to include")
    p_upload.set_defaults(func=cmd_upload)

    # ask
    p_ask = subparsers.add_parser("ask", help="Ask a question")
    p_ask.add_argument("store", help="Store name")
    p_ask.add_argument("question", help="Question to ask")
    p_ask.add_argument("--system-prompt", "-s", help="System prompt")
    p_ask.add_argument("--citations", "-c", action="store_true", help="Show citations")
    p_ask.set_defaults(func=cmd_ask)

    # chat
    p_chat = subparsers.add_parser("chat", help="Interactive chat mode")
    p_chat.add_argument("store", help="Store name")
    p_chat.add_argument("--system-prompt", "-s", help="System prompt")
    p_chat.set_defaults(func=cmd_chat)

    # delete
    p_delete = subparsers.add_parser("delete", help="Delete a store")
    p_delete.add_argument("store", help="Store name")
    p_delete.add_argument("--force", "-f", action="store_true", help="Skip confirmation")
    p_delete.set_defaults(func=cmd_delete)

    # files
    p_files = subparsers.add_parser("files", help="List files in a store")
    p_files.add_argument("store", help="Store name")
    p_files.set_defaults(func=cmd_files)

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    args.func(args)


if __name__ == "__main__":
    main()
