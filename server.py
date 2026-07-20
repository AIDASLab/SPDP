"""Local static host with live reload (AIDAS Lab guide, §6-2️⃣).

    pip install livereload
    python server.py

Serves this folder at http://localhost:8000 and auto-reloads on save.
"""
from livereload import Server

server = Server()
server.watch("index.html")
server.watch("static/*/*")
server.serve(root=".", port=8000)
