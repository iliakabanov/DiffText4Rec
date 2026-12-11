"""
Тексты книг для эмбеддингов по разметке DeepSeek (scripts/llm_books.py → data/processed/books_llm/books.jsonl).

    text = "title: …\\nabout: <summary>"                 — если в аннотации было, о чём книга;
    text = "title: …\\ncategories: <путь Amazon>"        — если enough_info = false (пустая аннотация).
Автора и жанровых меток в тексте нет: эмбеддинг должен отражать содержание книги, а не имя автора и не наш список
жанров.
Выход: data/processed/books_llm/items_text.parquet — parent_asin, text; эмбеддинги — scripts/embed_items.py
(строка матрицы ↔ строка этого файла; к id товаров после preprocess привязываются по parent_asin).

    python scripts/books_item_texts.py
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
LLM = ROOT / 'data/processed/books_llm/books.jsonl'
META = ROOT / 'data/processed/books_raw/meta.parquet'
OUT = ROOT / 'data/processed/books_llm/items_text.parquet'


def main() -> None:
    llm = pd.DataFrame([json.loads(l) for l in open(LLM, encoding='utf-8')]).drop_duplicates('parent_asin')
    meta = pq.read_table(META, columns=['parent_asin', 'title', 'author', 'categories']).to_pandas()
    df = llm[['parent_asin', 'summary', 'enough_info']].merge(meta, on='parent_asin', how='left').fillna('')

    def text(r) -> str:
        lines = [f'title: {r.title}']                     # автора нет: эмбеддинг — про содержание, не про имя
        if r.enough_info and r.summary:
            lines.append(f'about: {r.summary}')
        elif r.categories:
            lines.append(f"categories: {r.categories.removeprefix('Books > ')}")
        return '\n'.join(lines)

    df['text'] = [text(r) for r in df.itertuples()]
    df[['parent_asin', 'text']].to_parquet(OUT, index=False)
    lens = df['text'].str.len()
    print(f'{len(df):,} книг → {OUT.relative_to(ROOT)}; длина текста: медиана {lens.median():g}, q90 {lens.quantile(.9):g}, '
          f'max {lens.max()}; без описания (категории вместо about): {(~df["enough_info"].astype(bool)).sum():,}')
    print('пример:\n' + df['text'].iloc[0])


if __name__ == '__main__':
    main()
