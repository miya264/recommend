# JP_movies.py
import json
import os
from typing import List, Dict
from openai import OpenAI
from dotenv import load_dotenv

# --------------------
# .env 読み込み
# --------------------
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY が .env から読み込めていません")

client = OpenAI(api_key=OPENAI_API_KEY)

# --------------------
# 日本語 → 英語タイトル（検索用）
# --------------------
def ja_to_en_title(title_ja: str) -> dict:
    prompt = f"""
あなたは映画検索の補助AIです。
入力された日本語の映画タイトルを、MovieLens（英語タイトル）で検索しやすい形に変換してください。

ルール:
- 余計な説明は不要
- タイトルは短く
- 年が分かる場合のみ year に入れる
- 不確実な場合は year は null

出力は必ずJSONのみ：
{{"query_en": "...", "year": null または 1995}}

入力：{title_ja}
"""
    res = client.responses.create(model="gpt-5", input=prompt)
    try:
        return json.loads(res.output_text.strip())
    except Exception:
        return {"query_en": "", "year": None}

# --------------------
# 概要生成（日本語）
# --------------------
def generate_overview_ja(title_en: str, genres: str) -> str:
    prompt = f"""
以下の映画について、日本語で自然な映画概要を作成してください。

条件:
- 200〜300文字程度
- ネタバレしない
- ジャンルの特徴を反映
- 事実風の文体でOK

映画タイトル:
{title_en}

ジャンル:
{genres}
"""
    res = client.responses.create(model="gpt-5", input=prompt)
    return res.output_text.strip()

# --------------------
# ジャンルの日本語化（辞書変換）
# --------------------
GENRE_MAP_JA = {
    "Action": "アクション",
    "Adventure": "アドベンチャー",
    "Animation": "アニメ",
    "Children's": "キッズ",
    "Comedy": "コメディ",
    "Crime": "クライム",
    "Documentary": "ドキュメンタリー",
    "Drama": "ドラマ",
    "Fantasy": "ファンタジー",
    "Film-Noir": "フィルム・ノワール",
    "Horror": "ホラー",
    "Musical": "ミュージカル",
    "Mystery": "ミステリー",
    "Romance": "ロマンス",
    "Sci-Fi": "SF",
    "Thriller": "スリラー",
    "War": "戦争",
    "Western": "西部劇",
}

def genres_to_ja(genres: str) -> str:
    """
    MovieLensの genres 例: "Action|Sci-Fi|Thriller"
    → "アクション｜SF｜スリラー"
    """
    if not genres:
        return ""
    parts = str(genres).split("|")
    ja_parts = [GENRE_MAP_JA.get(p, p) for p in parts]
    return "｜".join(ja_parts)

# --------------------
# タイトル一括翻訳（おすすめ一覧向け）
# --------------------
def translate_titles_to_ja(titles_en: List[str]) -> Dict[str, str]:
    """
    英語タイトルのリストを日本語タイトルにまとめて変換して返す
    戻り値: { "Toy Story 2 (1999)": "トイ・ストーリー2（1999）", ... }

    NOTE:
    - MovieLensのタイトルは厳密な公式邦題とは限らない
    - 生成/翻訳なので誤差あり（PoC用途OK）
    """
    # 重複除去しつつ順序維持
    seen = set()
    uniq = []
    for t in titles_en:
        if t and t not in seen:
            seen.add(t)
            uniq.append(t)

    if not uniq:
        return {}

    # JSONで返させる（パースしやすい）
    prompt = f"""
あなたは映画タイトルの翻訳器です。
以下の英語の映画タイトル（年を含む）を、日本語の自然な表記にしてください。
出力は必ずJSONオブジェクトのみで、キーは元の英語タイトル、値は日本語タイトル。

ルール:
- 年があれば「（1999）」の形式で残す
- 直訳しすぎず、日本語として自然に
- 不明な場合も何かは出す（その場合はカタカナ寄りでもOK）

英語タイトル一覧:
{json.dumps(uniq, ensure_ascii=False)}

出力形式例:
{{
  "Toy Story (1995)": "トイ・ストーリー（1995）",
  ...
}}
"""
    res = client.responses.create(model="gpt-5", input=prompt)
    text = res.output_text.strip()
    try:
        data = json.loads(text)
        # 念のため文字列だけに絞る
        return {k: str(v) for k, v in data.items()}
    except Exception:
        # 失敗したら「英語をそのまま返す」
        return {t: t for t in uniq}
