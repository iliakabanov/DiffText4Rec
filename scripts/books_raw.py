"""
Amazon Reviews 2023 — Books: один потоковый проход по сжатым JSONL → компактный parquet-кэш.

    reviews.parquet — user_id, parent_asin, timestamp (мс), rating;
    meta.parquet    — parent_asin, title, subtitle, author, categories (через ' > '), description и features
                      (склеены, обрезаны), store, rating_number.
Дальше фильтры (окно по времени, рейтинг, k-core) и тексты считаются по кэшу за минуты, без повторного чтения
десятков миллионов строк.

    python scripts/books_raw.py --limit 100000 --out data/processed/books_raw_tmp     # проверка
    python scripts/books_raw.py                                                        # весь файл, ~30–40 мин
"""
from __future__ import annotations

import argparse
import gzip
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

try:
    import orjson
    loads = orjson.loads
except ImportError:                      # pragma: no cover
    import json
    loads = json.loads

ROOT = Path(__file__).resolve().parent.parent
CHUNK = 2_000_000
DESC_CHARS, FEAT_CHARS = 2000, 3000     # полные аннотации нужны языковой модели (scripts/llm_books.py)


def _join(x, limit: int) -> str:
    if not x:
        return ''
    s = ' '.join(t.strip() for t in x if isinstance(t, str) and t.strip()) if isinstance(x, list) else str(x)
    return s[:limit]


def stream(path: Path, limit: int | None):
    with gzip.open(path, 'rb') as f:
        for n, line in enumerate(f, 1):
            yield loads(line)
            if limit and n >= limit:
                return


def write_chunks(path: Path, rows_iter, schema: pa.Schema, label: str) -> int:
    t0, n = time.time(), 0
    cols = {c: [] for c in schema.names}
    with pq.ParquetWriter(path, schema, compression='zstd') as w:
        for row in rows_iter:
            for c, v in zip(schema.names, row):
                cols[c].append(v)
            n += 1
            if n % CHUNK == 0:
                w.write_table(pa.table(cols, schema=schema))
                cols = {c: [] for c in schema.names}
                print(f'  {label}: {n:,} строк, {time.time() - t0:.0f} с', flush=True)
        if cols[schema.names[0]]:
            w.write_table(pa.table(cols, schema=schema))
    print(f'{label}: всего {n:,} строк за {time.time() - t0:.0f} с → {path}', flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reviews', type=Path, default=ROOT / 'data/Books/Books.jsonl.gz')
    ap.add_argument('--meta', type=Path, default=ROOT / 'data/Books/meta_Books.jsonl.gz')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/processed/books_raw')
    ap.add_argument('--limit', type=int, help='первые N строк каждого файла — для проверки')
    ap.add_argument('--only-meta', action='store_true', help='пересобрать только meta.parquet')
    ap.add_argument('--desc-chars', type=int, default=DESC_CHARS)
    ap.add_argument('--feat-chars', type=int, default=FEAT_CHARS)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if not args.only_meta:
        rev_schema = pa.schema([('user_id', pa.string()), ('parent_asin', pa.string()),
                                ('timestamp', pa.int64()), ('rating', pa.float32())])
        write_chunks(args.out / 'reviews.parquet',
                     ((r.get('user_id'), r.get('parent_asin'), r.get('timestamp'), r.get('rating'))
                      for r in stream(args.reviews, args.limit)), rev_schema, 'отзывы')

    meta_schema = pa.schema([('parent_asin', pa.string()), ('title', pa.string()), ('subtitle', pa.string()),
                             ('author', pa.string()), ('categories', pa.string()), ('description', pa.string()),
                             ('features', pa.string()), ('store', pa.string()), ('rating_number', pa.int64())])

    def meta_rows():
        for r in stream(args.meta, args.limit):
            author = r.get('author')
            yield (r.get('parent_asin'), r.get('title') or '', r.get('subtitle') or '',
                   (author.get('name') or '') if isinstance(author, dict) else '',
                   ' > '.join(r.get('categories') or []), _join(r.get('description'), args.desc_chars),
                   _join(r.get('features'), args.feat_chars), r.get('store') or '', r.get('rating_number'))

    write_chunks(args.out / 'meta.parquet', meta_rows(), meta_schema, 'метаданные')


if __name__ == '__main__':
    main()
