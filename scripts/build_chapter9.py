"""Generate the Chapter 9 lecture and companion from its editable content."""
import json
from build_early_chapters import ROOT, build_chapters


if __name__ == '__main__':
    chapter = json.loads((ROOT / 'content/chapter9.json').read_text())
    build_chapters([chapter], ROOT / 'slides/chapter9-metadata.json')
