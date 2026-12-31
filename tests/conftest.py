"""Shared test setup. pytest loads this file before any test module."""

import os
import tempfile

# Must run before config.py is imported, because importing it loads .env.
os.environ["PYTHON_DOTENV_DISABLED"] = "1"  # never read the real .env
os.environ["GROQ_API_KEY"] = ""  # no key, so no Groq call is possible
os.environ["DATABASE_URL"] = "sqlite://"  # in-memory, never the real database
os.environ["CHROMA_PERSIST_DIR"] = os.path.join(tempfile.gettempdir(), "crisis-command-tests")  # not chroma_data
