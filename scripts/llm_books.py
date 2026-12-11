"""
Описания и жанры книг языковой моделью (DeepSeek API, OpenAI-совместимый) — для текстовых эмбеддингов Books.

На вход модели — название, автор, путь категорий Amazon, аннотация издателя (features) и прочий текст (description:
часто рецензии и биография). Модель пишет только по присланному тексту, без своих знаний о книге: иначе у известных
старых книг описания богаче, чем у новинок, и эмбеддинги разъедутся по «известности».

Выход — JSON на книгу:
    summary     — 2–3 предложения по-английски, о чём книга (без рекламы, наград, отзывов, биографии автора);
    fiction, audience (children / middle_grade / young_adult / adult);
    genre, subgenres — свободные короткие метки (проход 1: по ним потом собирается фиксированный список жанров);
    series {name, number} — если серия названа в тексте; enough_info — есть ли в тексте, о чём книга.
Результаты дописываются в JSONL (повторный запуск пропускает готовые книги), в конце — сводка и стоимость.

Ключ — переменная окружения DEEPSEEK_API_KEY или файл ~/.deepseek_api_key (вне репозитория).

    python scripts/llm_books.py --dry-run                         # показать запрос, без API
    python scripts/llm_books.py --sample 200 --out data/processed/books_llm/pilot.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ROOT / 'checkpoints/books_candidate_items.parquet'
META = ROOT / 'data/processed/books_raw/meta.parquet'
BLURB_CHARS, OTHER_CHARS = 2500, 1200
AUDIENCES = ('children', 'middle_grade', 'young_adult', 'adult', 'unknown')
GENRES = (
    # художественные
    'mystery', 'thriller', 'romance', 'fantasy', 'science fiction', 'horror', 'historical fiction', 'literary fiction',
    'action & adventure', 'humor', 'western', 'graphic novel', 'picture book',
    "children's fiction", 'poetry & short stories',
    # нехудожественные
    'biography & memoir', 'history', 'true crime', 'self-help', 'religion & spirituality', 'business & money',
    'cooking', 'crafts & hobbies', 'health & fitness', 'parenting & family', 'politics & society', 'science & nature',
    'travel', 'arts & photography', 'reference & education', 'sports',
    'other', 'unknown',
)

SYSTEM = """You write neutral catalog descriptions of books for a recommender-system research dataset.
For each book you get its title, author, Amazon category path, the publisher's blurb and sometimes other text
(which may contain critics' reviews and the author's biography).

Rules:
- Use ONLY the information in the given text. Do not add facts from your own knowledge of the book, its author or its series.
- enough_info: false if the given text does not tell what the book is about (empty, or only marketing and praise).
  Then summary is "", fiction is null, audience is "unknown", genre is "unknown", subgenres and themes are [],
  series is {"name": null, "number": null} unless the title itself states the series - never guess from memory.
- summary: 2-3 sentences in English about what the book is about. Fiction: premise, main character's situation, setting
  (place and time), central conflict, tone. Nonfiction: subject, scope and approach. No marketing: no awards, bestseller
  status, reviews or praise, comparisons to other authors or books, author biography, edition or format details.
  Do not repeat the title or the author's name.
- fiction: true for novels, stories, poetry, picture books with a story; false otherwise.
- audience: one of "children", "middle_grade", "young_adult", "adult".
- genre: exactly one value from this list (the broad genre: what kind of story or book it is; choose the closest one,
  "other" if none fits):
  GENRE_LIST
  Faith-based (Christian) books and "women's fiction" are not genres here: choose the genre by the kind of story
  (e.g. romance, mystery, literary fiction) and express them as a subgenre ("christian romance", "christian suspense",
  "women's fiction") or a theme ("faith").
- subgenres: 0-3 lowercase labels that are MORE SPECIFIC than the genre, e.g. for mystery "cozy mystery",
  "police procedural", "historical mystery"; for romance "regency romance", "paranormal romance", "romantic suspense";
  for fantasy "urban fantasy", "epic fantasy"; for thriller "psychological thriller", "legal thriller", "espionage".
  Never repeat the genre itself and never use generic words alone ("mystery", "romance", "thriller", "suspense",
  "crime", "fiction", "paranormal", "drama"). Singular form, words separated by spaces (no hyphens).
- themes: 0-3 short lowercase topics or settings that are not subgenres, e.g. "world war ii", "small town", "birds",
  "christmas", "serial killer", "time travel". Singular form, no hyphens.
- series: {"name": ..., "number": ...} only if the given text names a series; number only if the text states it
  (an integer), otherwise null. If no series is named: {"name": null, "number": null}.

Answer with json only, exactly in this format:
{"enough_info": true, "summary": "...", "fiction": true, "audience": "adult", "genre": "mystery",
 "subgenres": ["cozy mystery"], "themes": ["small town", "baking"], "series": {"name": "Hannah Swensen Mysteries", "number": 3}}"""
SYSTEM = SYSTEM.replace('GENRE_LIST', ', '.join(f'"{g}"' for g in GENRES))


def book_prompt(r) -> str:
    parts = [f'title: {r.title}']
    if r.author:
        parts.append(f'author: {r.author}')
    if r.categories:
        parts.append(f"categories: {r.categories.removeprefix('Books > ')}")
    parts.append(f'blurb: {(r.features or "")[:BLURB_CHARS] or "(none)"}')
    if r.description:
        parts.append(f'other text: {r.description[:OTHER_CHARS]}')
    return '\n'.join(parts)


def api_key() -> str:
    """DEEPSEEK_API_KEY из окружения или из файла ~/.deepseek_api_key (вне репозитория — не попадёт в git)."""
    key = os.environ.get('DEEPSEEK_API_KEY')
    path = Path.home() / '.deepseek_api_key'
    if not key and path.exists():
        key = path.read_text(encoding='utf-8').strip()
    if not key:
        raise SystemExit('нет ключа: задайте DEEPSEEK_API_KEY или положите ключ в ~/.deepseek_api_key')
    return key


def valid(d: dict) -> bool:
    return (isinstance(d.get('enough_info'), bool) and isinstance(d.get('summary'), str)
            and (isinstance(d.get('fiction'), bool) or (d.get('fiction') is None and not d['enough_info']))
            and d.get('audience') in AUDIENCES and d.get('genre') in GENRES
            and isinstance(d.get('subgenres'), list) and isinstance(d.get('themes'), list)
            and isinstance(d.get('series'), dict))


async def one(client, sem, args, r, out_f, stats):
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': book_prompt(r)}]
    extra = {'thinking': {'type': args.thinking}}
    async with sem:
        for attempt in range(args.retries):
            try:
                resp = await client.chat.completions.create(
                    model=args.model, messages=msgs, response_format={'type': 'json_object'},
                    max_tokens=args.max_tokens, extra_body=extra)
                text = (resp.choices[0].message.content or '').strip()
                d = json.loads(text) if text else None
                if d is None or not valid(d):
                    raise ValueError(f'невалидный ответ: {text[:200]!r}')
                u = resp.usage.model_dump() if resp.usage else {}
                out_f.write(json.dumps({'parent_asin': r.parent_asin, 'model': args.model, 'thinking': args.thinking,
                                        **d, 'usage': u}, ensure_ascii=False) + '\n')
                out_f.flush()
                stats['ok'] += 1
                for k in ('prompt_cache_hit_tokens', 'prompt_cache_miss_tokens', 'completion_tokens'):
                    stats[k] += u.get(k) or 0
                stats['reasoning_tokens'] += ((u.get('completion_tokens_details') or {}).get('reasoning_tokens') or 0)
                return
            except Exception as e:                                         # noqa: BLE001 — повтор с паузой
                stats['retries'] += 1
                last = e
                await asyncio.sleep(2 ** attempt)
        stats['failed'] += 1
        print(f'  не удалось {r.parent_asin}: {last}', flush=True)


async def run(args, todo: pd.DataFrame) -> Counter:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key(), base_url='https://api.deepseek.com', timeout=600)
    sem = asyncio.Semaphore(args.concurrency)
    stats = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.out, 'a', encoding='utf-8') as out_f:
        tasks = [asyncio.create_task(one(client, sem, args, r, out_f, stats)) for r in todo.itertuples()]
        for i, t in enumerate(asyncio.as_completed(tasks), 1):
            await t
            if i % 50 == 0 or i == len(tasks):
                print(f'  {i}/{len(tasks)}, {time.time() - t0:.0f} с, ошибок {stats["failed"]}', flush=True)
    return stats


def summary(args) -> None:
    rows = [json.loads(l) for l in open(args.out, encoding='utf-8')]
    df = pd.DataFrame(rows)
    u = pd.json_normalize(df['usage'])
    hit, miss = u.get('prompt_cache_hit_tokens', 0).sum(), u.get('prompt_cache_miss_tokens', 0).sum()
    out = u['completion_tokens'].sum()
    cost = (hit * args.price[0] + miss * args.price[1] + out * args.price[2]) / 1e6
    n = len(df)
    print(f'\nкниг {n}: токенов на книгу — вход {(hit + miss) / n:.0f} (из кэша {hit / max(hit + miss, 1):.0%}), '
          f'выход {out / n:.0f}; стоимость ${cost:.4f}, на 57,5 тыс. книг ≈ ${cost / n * 57_528:.2f} (по ценам --price)')
    print(f'enough_info = false: {(~df["enough_info"]).mean():.1%}; fiction {(df["fiction"] == True).mean():.1%}; '
          f'audience: {df["audience"].value_counts(normalize=True).round(3).to_dict()}')
    print('жанры:', df['genre'].value_counts().to_dict())
    sub = Counter(s for l in df['subgenres'] for s in l)
    print(f'поджанры: разных {len(sub)}, одиночек {sum(v == 1 for v in sub.values())}; топ-40:', sub.most_common(40))
    if 'themes' in df:
        th = Counter(s for l in df['themes'] for s in l)
        print(f'темы: разных {len(th)}; топ-30:', th.most_common(30))
    print(f'серия указана: {df["series"].map(lambda s: bool(s.get("name"))).mean():.1%}')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', type=Path, default=ITEMS, help='parquet с колонкой parent_asin — какие книги размечать')
    ap.add_argument('--model', default='deepseek-flash')
    ap.add_argument('--thinking', default='disabled', choices=['disabled', 'enabled'])
    ap.add_argument('--sample', type=int, help='случайные N книг (иначе все кандидаты)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--concurrency', type=int, default=16)
    ap.add_argument('--retries', type=int, default=4)
    ap.add_argument('--max-tokens', type=int, default=1200)
    ap.add_argument('--price', type=float, nargs=3, default=[0.006, 0.3, 1.2],
                    help='$ за 1M токенов: вход из кэша, вход без кэша, выход (deepseek-flash, пиковые часы)')
    ap.add_argument('--out', type=Path, default=ROOT / 'data/processed/books_llm/pilot.jsonl')
    ap.add_argument('--dry-run', action='store_true', help='показать системный промпт и пример запроса, без API')
    ap.add_argument('--summary-only', action='store_true')
    args = ap.parse_args()

    if args.summary_only:
        summary(args)
        return
    asins = pd.read_parquet(args.items)['parent_asin']
    if args.sample:
        asins = asins.sample(args.sample, random_state=args.seed)
    meta = pq.read_table(META).to_pandas().set_index('parent_asin').reindex(asins).fillna('')
    meta = meta.reset_index()
    if args.dry_run:
        print(SYSTEM, '\n', '-' * 80)
        for r in meta.head(2).itertuples():
            print(book_prompt(r), '\n', '-' * 80)
        return
    done = set()
    if args.out.exists():
        done = {json.loads(l)['parent_asin'] for l in open(args.out, encoding='utf-8')}
    todo = meta[~meta['parent_asin'].isin(done)]
    print(f'книг {len(meta)}, уже готово {len(done)}, к обработке {len(todo)}; модель {args.model}, thinking {args.thinking}')
    if len(todo):
        stats = asyncio.run(run(args, todo))
        print(f'готово: {stats["ok"]}, не удалось {stats["failed"]}, повторов {stats["retries"]}')
    summary(args)


if __name__ == '__main__':
    random.seed(0)
    main()
