"""Generate the Chapter 12 deck and companion from its editable content."""
import json
from build_early_chapters import ROOT, build_chapters


if __name__ == '__main__':
    chapter = json.loads((ROOT / 'content/chapter12.json').read_text())
    build_chapters([chapter], ROOT / 'slides/chapter12-metadata.json')
