"""Root conftest: ensure the project root is on sys.path for all tests."""

import os
import sys

# Make the project root importable without an editable install
sys.path.insert(0, os.path.dirname(__file__))
