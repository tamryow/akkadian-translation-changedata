#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_sentences_oare.py

Sentences_Oare_FirstWord_LinNum.csv と published_texts.csv を結合し、
文単位の (transliteration, translation) ペアを生成する。

【処理概要】
1. Sentences_Oare (9,782 行) の text_uuid で published_texts (7,991 行) の
   oare_id と結合 → 各文の翻字と翻訳を取得
2. 各テキストの翻字全文を first_word_spelling をもとに文単位に分割
3. train.csv と重複するテキスト (text_uuid) は除外
4. 出力: output/sentences_oare_pairs.csv

【出力列】
  transliteration, translation, source, text_uuid, display_name
"""

import pandas as pd
import re
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR  = os.path.join(BASE_DIR, 'data')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')


# ────────────────────────────────────────────────────────────────
# ユーティリティ関数
# ────────────────────────────────────────────────────────────────

def normalize_token(s: str) -> str:
    """
    楔形文字翻字トークンを正規化する。
    ・サブスクリプト数字 → 通常数字
    ・小文字化
    ・前後の空白除去
    """
    if not isinstance(s, str):
        return ''
    # サブスクリプト数字を通常数字に変換
    trans = str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789')
    s = s.translate(trans)
    # アクサン記号を保持しつつ小文字化
    return s.strip().lower()


def fix_newlines(text: str) -> str:
    """
    CSV にエスケープされた改行 (\\n) を実際の改行に変換する。
    """
    if not isinstance(text, str):
        return ''
    return text.replace('\\n', '\n').replace('\\t', '\t')


# ────────────────────────────────────────────────────────────────
# 分割アルゴリズム
# ────────────────────────────────────────────────────────────────

def find_token_positions(tokens: list, first_words: list) -> list:
    """
    tokens のリストの中から各 first_word を順に探し、文字位置（トークンインデックス）を返す。
    見つからない場合は -1。前の文の開始位置より後のものを採用する。
    """
    positions = []
    search_from = 0  # 前の文よりも後から検索する

    for fw in first_words:
        fw_norm = normalize_token(fw)
        found = -1
        if fw_norm:
            for i in range(search_from, len(tokens)):
                tok_norm = normalize_token(tokens[i])
                if tok_norm == fw_norm:
                    found = i
                    search_from = i + 1
                    break
        positions.append(found)

    return positions


def split_by_first_word(text: str, sents: pd.DataFrame) -> list:
    """
    翻字全文を first_word_spelling でトークン境界に沿って分割する。
    成功した文ペアのリストを返す。失敗した場合は空リスト。
    """
    tokens = text.split()
    if not tokens:
        return []

    first_words = sents['first_word_spelling'].fillna('').tolist()
    positions   = find_token_positions(tokens, first_words)

    valid_count = sum(1 for p in positions if p >= 0)
    if valid_count < max(1, len(sents) // 2):
        # 半数以上の first_word が見つからなければ失敗
        return []

    pairs = []
    for i, (pos, row) in enumerate(zip(positions, sents.itertuples())):
        if pos < 0:
            continue

        # 終了位置: 次の有効な境界 or テキスト末尾
        end_pos = len(tokens)
        for j in range(i + 1, len(positions)):
            if positions[j] >= 0:
                end_pos = positions[j]
                break

        segment = ' '.join(tokens[pos:end_pos]).strip()
        if segment and isinstance(row.translation, str) and row.translation.strip():
            pairs.append({
                'transliteration': segment,
                'translation': row.translation.strip(),
            })

    return pairs


def split_equal(text: str, sents: pd.DataFrame) -> list:
    """
    翻字全文をトークン数で等分割するフォールバック。
    first_word_spelling が全て不明な場合に使用。
    """
    tokens = text.split()
    n      = len(sents)
    if not tokens or n == 0:
        return []

    seg_size = max(1, len(tokens) // n)
    pairs    = []

    for i, row in enumerate(sents.itertuples()):
        start   = i * seg_size
        end     = (i + 1) * seg_size if i < n - 1 else len(tokens)
        segment = ' '.join(tokens[start:end]).strip()

        if segment and isinstance(row.translation, str) and row.translation.strip():
            pairs.append({
                'transliteration': segment,
                'translation': row.translation.strip(),
            })

    return pairs


def split_text_by_sentences(transliteration_raw: str, sentences_df: pd.DataFrame) -> list:
    """
    1 テキストの翻字全文を文単位に分割してペアを生成する。

    Args:
        transliteration_raw: published_texts.transliteration の生の値
        sentences_df       : このテキストの Sentences_Oare 行

    Returns:
        [{'transliteration': ..., 'translation': ...}, ...]
    """
    text = fix_newlines(transliteration_raw)
    if not text or not text.strip():
        return []

    sents = sentences_df.sort_values('sentence_obj_in_text').reset_index(drop=True)
    n     = len(sents)
    if n == 0:
        return []

    # ── 1 文のみ: テキスト全体をそのまま使用 ──
    if n == 1:
        tr  = text.strip()
        eng = sents.iloc[0]['translation']
        if tr and isinstance(eng, str) and eng.strip():
            return [{'transliteration': tr, 'translation': eng.strip()}]
        return []

    # ── 複数文: first_word_spelling で分割 ──
    pairs = split_by_first_word(text, sents)
    if pairs:
        return pairs

    # ── フォールバック: 等分割 ──
    return split_equal(text, sents)


# ────────────────────────────────────────────────────────────────
# メイン処理
# ────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── データ読み込み ──
    sentences  = pd.read_csv(os.path.join(DATA_DIR, 'Sentences_Oare_FirstWord_LinNum.csv'))
    pub_texts  = pd.read_csv(os.path.join(DATA_DIR, 'published_texts.csv'))
    train      = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'))

    n_unique_sent = sentences['text_uuid'].nunique()

    # transliteration がある行のみ使用
    pub_valid = pub_texts[pub_texts['transliteration'].notna()][['oare_id', 'transliteration']].copy()
    pub_valid = pub_valid.rename(columns={'oare_id': 'text_uuid'})

    # train の oare_id セット (除外用)
    train_ids = set(train['oare_id'].dropna().astype(str))

    # ── 結合 ──
    merged = sentences.merge(pub_valid, on='text_uuid', how='inner')

    # ── テキストごとに処理 ──
    all_pairs = []
    n_excluded_train = 0
    n_processed      = 0
    n_single         = 0
    n_multi          = 0
    n_fw_success     = 0
    n_fallback       = 0

    for text_uuid, group in merged.groupby('text_uuid'):
        # train に含まれるテキストは除外
        if str(text_uuid) in train_ids:
            n_excluded_train += 1
            continue

        n_processed += 1
        transliteration = group.iloc[0]['transliteration']
        display_name    = group.iloc[0].get('display_name', '') if 'display_name' in group.columns else ''

        sents = group.sort_values('sentence_obj_in_text').reset_index(drop=True)
        n_sents = len(sents)

        if n_sents == 1:
            n_single += 1
        else:
            n_multi += 1

        pairs = split_text_by_sentences(transliteration, sents)

        # first_word 成功か等分割かを記録
        if n_sents > 1:
            text_fixed = fix_newlines(transliteration)
            fw_pairs   = split_by_first_word(text_fixed, sents)
            if fw_pairs:
                n_fw_success += 1
            else:
                n_fallback += 1

        for p in pairs:
            t_len = len(str(p['transliteration']))
            e_len = len(str(p['translation']))
            if t_len < 10 or e_len < 5:
                continue  # 極端に短いペアは除外

            all_pairs.append({
                'transliteration': p['transliteration'],
                'translation'    : p['translation'],
                'source'         : 'sentences_oare',
                'text_uuid'      : text_uuid,
                'display_name'   : display_name,
            })

    # ── 保存 ──
    if not all_pairs:
        sys.exit("ペアが生成されませんでした。データ構造を確認してください。")

    result_df = pd.DataFrame(all_pairs)
    out_path  = os.path.join(OUTPUT_DIR, 'sentences_oare_pairs.csv')
    result_df.to_csv(out_path, index=False, encoding='utf-8-sig')

    # ── レポート ──
    report_lines = [
        "=" * 60,
        "Sentences_Oare ペア生成レポート",
        "=" * 60,
        f"Sentences_Oare 総行数    : {len(sentences):,}",
        f"  ユニーク text_uuid     : {n_unique_sent:,}",
        f"published_texts (翻字あり): {len(pub_valid):,}",
        f"train.csv 総行数          : {len(train):,}",
        "",
        f"結合後テキスト数          : {merged['text_uuid'].nunique():,}",
        f"  train 除外              : {n_excluded_train:,}",
        f"  処理テキスト数          : {n_processed:,}",
        f"    うち単文              : {n_single:,}",
        f"    うち複数文            : {n_multi:,}",
        f"      first_word 成功     : {n_fw_success:,}",
        f"      等分割フォールバック : {n_fallback:,}",
        "",
        f"生成ペア数                : {len(all_pairs):,}",
        f"出力ファイル              : {out_path}",
    ]

    tl_lens = result_df['transliteration'].str.len()
    en_lens = result_df['translation'].str.len()
    report_lines += [
        "",
        f"翻字長: mean={tl_lens.mean():.0f}, median={tl_lens.median():.0f}",
        f"英訳長: mean={en_lens.mean():.0f}, median={en_lens.median():.0f}",
        "",
        "サンプル (最初の5件):",
    ]
    for _, row in result_df.head(5).iterrows():
        t = str(row['transliteration'])[:80].replace('\n', ' ')
        e = str(row['translation'])[:80]
        report_lines.append(f"  [TL] {t}...")
        report_lines.append(f"  [EN] {e}...")
        report_lines.append("")

    report_text = "\n".join(report_lines)

    report_path = os.path.join(OUTPUT_DIR, 'sentences_oare_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    # Windows ターミナル向け: ASCII のみ出力
    print(f"[build_sentences_oare] 完了")
    print(f"  処理テキスト: {n_processed}")
    print(f"  生成ペア数  : {len(all_pairs)}")
    print(f"  出力        : {out_path}")
    print(f"  レポート    : {report_path}")


if __name__ == '__main__':
    main()
