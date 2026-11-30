"""Local line editor for marking text lines on CDLI sides by hand (temporary tool; standard library only).

Serves index.html, the tasks written by line_editor/prepare.py and their images, and saves each side's marks to
<data>/marks/<side>.json on every change. Nothing leaves the machine. Afterwards line_editor/to_training.py turns the
sides marked done into training faces.

    python -m line_segmentation.data.truth.line_editor.server            # then open http://localhost:8765
    python -m line_segmentation.data.truth.line_editor.server --port 8800 --data <hand_labels folder>
"""
import argparse
import json
import os
import re
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = re.compile(r'^[A-Za-z0-9_.,-]+$')


def make_handler(data):
    marks_dir = os.path.join(data, 'marks')
    os.makedirs(marks_dir, exist_ok=True)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path in ('/', '/index.html'):
                return self.send_file(os.path.join(HERE, 'index.html'), 'text/html; charset=utf-8')
            if path == '/api/tasks':
                tasks = json.load(open(os.path.join(data, 'tasks.json'), encoding='utf-8'))
                for t in tasks:
                    mp = os.path.join(marks_dir, t['side'] + '.json')
                    if os.path.exists(mp):
                        t['saved'] = json.load(open(mp, encoding='utf-8'))
                return self.send_json(tasks)
            m = re.match(r'^/img/([A-Za-z0-9_.,-]+\.jpg)$', path)
            if m:
                return self.send_file(os.path.join(data, 'img', m.group(1)), 'image/jpeg')
            self.send_error(404)

        def send_file(self, p, ctype):
            if not os.path.exists(p):
                return self.send_error(404)
            body = open(p, 'rb').read()
            self.send_response(200)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            m = re.match(r'^/api/save/([A-Za-z0-9_.,-]+)$', self.path)
            if not m or not SIDE.match(m.group(1)):
                return self.send_error(404)
            n = int(self.headers.get('Content-Length', 0))
            d = json.loads(self.rfile.read(n).decode('utf-8'))
            rec = dict(side=m.group(1), status=d.get('status', 'todo'), note=str(d.get('note', ''))[:500],
                       lines=[[round(float(v), 1) for v in l[:4]] for l in d.get('lines', [])],
                       dividers=[[round(float(v), 1) for v in l[:4]] for l in d.get('dividers', [])],
                       columns=d.get('columns', 'unknown') if d.get('columns') in ('unknown', 'none', 'marked') else 'unknown')
            tmp = os.path.join(marks_dir, m.group(1) + '.json.tmp')
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(rec, f, ensure_ascii=False)
            os.replace(tmp, os.path.join(marks_dir, m.group(1) + '.json'))
            self.send_json({'ok': True})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', default='tablet_data/cdli_priority_located/hand_labels')
    ap.add_argument('--port', type=int, default=8765)
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.data, 'tasks.json')):
        raise SystemExit(f'no tasks.json in {a.data}: run line_editor/prepare.py first')
    srv = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(os.path.abspath(a.data)))
    print(f'line editor on http://localhost:{a.port}  (marks -> {a.data}/marks/; Ctrl+C to stop)', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
