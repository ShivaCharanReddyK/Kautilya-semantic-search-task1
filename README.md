Semantic Search CLI (Twitter API Postman)
-----------------------------------------

Prereqs
- Python 3.10+ installed.
- (Recommended) Virtual environment.

Setup
1) Create & activate venv (optional):
   python -m venv .venv
   .\.venv\Scripts\activate

2) Install dependencies:
   pip install -r requirements.txt

3) (If the index cache is missing or you want a fresh one) build the index explicitly:
   python semantic_search.py --query "ping" --k 1 --rebuild
   - This downloads the model and writes semantic_index.pkl.

Run a query
- First run downloads the embedding model and builds the index cache.
- Example:
   python semantic_search.py --query "How do I fetch tweets with expansions?" --k 3

Flags
- --query   (required) Natural-language query string.
- --k       Number of results to return (default 5).
- --rebuild Force rebuild of the cached index (semantic_index.pkl).

Index behavior
- Builds semantic_index.pkl on first run in this folder using the Postman collection.
- Reuses the cache for speed; pass --rebuild if you change the collection JSON or want a fresh embed.
- If a stale or incompatible cache is detected, the script auto-rebuilds and warns to stderr.

Project files
- semantic_search.py                      Main CLI and search logic.
- requirements.txt                        Python dependencies.
- Twitter API v2.postman_collection.json  Source documentation data.
