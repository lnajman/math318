"""Generate the Chapter 8 lecture and companion from its editable content."""
import json
from build_early_chapters import ROOT, build_chapters

if __name__ == '__main__':
    chapter = json.loads((ROOT / 'content/chapter8.json').read_text())
    build_chapters([chapter], ROOT / 'slides/chapter8-metadata.json')
