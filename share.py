"""Build a zip to send to a friend: the app and setup files only, no songs, recordings or Python environment.

Usage: share.py [output.zip]     (default: Downloads\\Pitch Trace.zip)
"""
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["live.py", "songs.py", "separate.py", "Live.bat", "Setup.bat", "requirements.txt", "README.md", "HOW_IT_WORKS.md"]


def main(out):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(os.path.join(HERE, name), os.path.join("Pitch Trace", name))
    print(f"wrote {out} ({os.path.getsize(out) // 1024} KB)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.expanduser("~"), "Downloads", "Pitch Trace.zip"))
