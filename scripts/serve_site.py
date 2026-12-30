"""Serve the rendered student directory locally with room for concurrent assets."""
from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import argparse
ROOT=Path(__file__).resolve().parents[1]
class StudentServer(ThreadingHTTPServer):
    request_queue_size=128
    daemon_threads=True

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    if not 1<=args.port<=65535:parser.error('port must be between 1 and 65535')
    site=ROOT/'_site'
    if not (site/'index.html').is_file():parser.error('Run quarto render first.')
    server=StudentServer(('127.0.0.1',args.port),partial(SimpleHTTPRequestHandler,directory=str(site)))
    print(f'Student site: http://127.0.0.1:{args.port}/lecture-slides.html',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
