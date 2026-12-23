"""python -m qre.web [--port 8000] [--open] [--qre-run build/apps/qre_run] [--qre-stream build/apps/qre_stream]
                    [--cache-dir runs/cache] [--demo]"""
import argparse
import os

from qre.web.server import serve


def main():
    p = argparse.ArgumentParser(prog="qre.web", description="Interactive portfolio risk app (Phases 15 and 20 to 22)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8000),
                   help="default: $PORT if set, otherwise 8000")
    p.add_argument("--qre-run", help="path to the qre_run executable (default: build/apps/qre_run)")
    p.add_argument("--qre-stream", help="path to the qre_stream executable (default: build/apps/qre_stream)")
    p.add_argument("--cache-dir", help="price cache directory (default: runs/cache)")
    p.add_argument("--open", action="store_true", help="open the app in the browser")
    p.add_argument("--demo", action="store_true",
                   help="public demo: stored prices only, with limits (qre.web.demo)")
    p.add_argument("--no-accounts", action="store_true",
                   help="no sign-in, saved portfolios or jobs (otherwise DATABASE_URL/REDIS_URL, or runs/qre.db)")
    a = p.parse_args()
    serve(a.host, a.port, a.cache_dir, a.qre_run, a.open, a.qre_stream, a.demo, not a.no_accounts)


if __name__ == "__main__":
    main()
