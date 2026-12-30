"""Generate the Chapter 13 deck and companion from its editable content."""
import json
from build_early_chapters import ROOT, build_chapters


if __name__ == '__main__':
    chapter = json.loads((ROOT / 'content/chapter13.json').read_text())
    build_chapters([chapter], ROOT / 'slides/chapter13-metadata.json')
