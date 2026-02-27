"""
包括的なAkkadian-English翻訳ペア抽出スクリプト
qualifying_en_dedup.csv から 4 種類のパターンでペアを抽出する

Pattern 1 (inline_comma): transliteration, "English"  (AOATT スタイル)
Pattern 2 (quote_paren):  'English' (transliteration) (Barjamovic注釈スタイル)
Pattern 3 (parallel):      Larsen 2010 スタイル - Akkadian ブロック + 英語ブロック
Pattern 4 (interlinear):  AKT 5 スタイル - 交互 Akkadian/英語行
"""

import csv
import re
import json
from collections import defaultdict

# ========== 共通フィルタ ==========

def is_bad_transliteration(t):
    """品質の低い翻字かどうか判定"""
    t = t.strip()
    # 長さチェック
    if len(t) < 5 or len(t) > 600:
        return True
    # ハイフン付きシラブルが最低1つ（両辺が2-6文字のAkkadianシラブル）
    akk_syllables = re.findall(r'\b[a-z]{2,6}-[a-z]{2,6}\b', t.lower())
    if len(akk_syllables) < 1:
        return True
    # 完全な英語文章（英語の高頻度機能語が半数以上）
    words = t.lower().split()
    english_function_words = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'are', 'was', 'were',
                              'have', 'has', 'he', 'she', 'they', 'we', 'you', 'it', 'that',
                              'this', 'but', 'not', 'with', 'from', 'for', 'his', 'her', 'if',
                              'then', 'when', 'who', 'which', 'by', 'at', 'on', 'or', 'so',
                              'be', 'do', 'an', 'as', 'its', 'our', 'their', 'also', 'may',
                              'would', 'should', 'could', 'these', 'those', 'about', 'after',
                              'before', 'no', 'one', 'two', 'three', 'four', 'five', 'six',
                              'they', 'been', 'into', 'there', 'here', 'where', 'what', 'how',
                              'all', 'each', 'both', 'more', 'most', 'other', 'some', 'such',
                              'up', 'out', 'him', 'them', 'me', 'my', 'your', 'her', 'we'}
    if len(words) >= 4:
        en_ratio = sum(1 for w in words if w in english_function_words) / len(words)
        if en_ratio > 0.55:
            return True
    # 最初の単語が英語の動詞/前置詞+英語のような構造（明らかに英語文章）
    if re.match(r'^(In |The |This |It |He |She |They |We |A |An |When |If |Then |For |But |And |Or |So |Now )', t):
        return True
    return False

def is_bad_translation(e):
    """品質の低い翻訳かどうか判定"""
    e = e.strip()
    if len(e) < 5 or len(e) > 1000:
        return True
    # 学術的な引用・参照（特定のパターン）
    bad_prefixes = ['see ', 'cf.', 'ahw', 'cad ', 'cf ', 'ibid', 'op. cit',
                    'see also', 'note ', 'p.', 'pp.', 'vol.', 'n.',
                    'tadmor', 'birot ', 'glassner ', 'berlin ', 'wien ',
                    'remainder', 'erasure', 'uninscribed', 'four times',
                    'twice impressed', 'group voc.', 'alias ']
    e_lower = e.lower()
    for bp in bad_prefixes:
        if e_lower.startswith(bp):
            return True
    # 年号のみ（4桁の年+区切り文字）
    if re.match(r'^\d{4}[;\.,]\s*$', e):
        return True
    # 場所名+年号のパターン（出版情報）
    if re.match(r'^[A-Z][a-z]+ \d{4}$', e.strip()):
        return True
    # Akkadian的な文字が多すぎる（翻訳側にAkkadianが混入）
    akk_chars = len(re.findall(r'\b[a-z]{2,6}-[a-z]{2,6}\b', e.lower()))
    total_words = len(e.split())
    if total_words > 3 and akk_chars / max(total_words, 1) > 0.45:
        return True
    return False

def clean_text(text):
    """テキストクリーニング"""
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\n+', '\n', text)
    return text

# ========== Pattern 1: inline_comma ==========
# 例: transliteration, "English translation"

INLINE_COMMA_PATTERNS = [
    # パターン1: text, "English"
    re.compile(r'([a-z]+-[a-z\-]+[a-z0-9\s\.\-\[\]<>]*?),\s*[\"\u201c]([^\"\u201d]{5,200})[\"\u201d]', re.IGNORECASE),
    # パターン2: text, 'English'
    re.compile(r"([a-z]+-[a-z\-]+[a-z0-9\s\.\-\[\]<>]*?),\s*'([^']{5,200})'", re.IGNORECASE),
    # パターン3: text (English)  ← 括弧内英語
    re.compile(r'([a-z]+-[a-z\-]+[a-z0-9\s\.\-\[\]<>]*?)\s+\(([A-Z][a-z]{3,}[^)]{5,150})\)', re.IGNORECASE),
]

def extract_inline_comma(text, pdf_name):
    pairs = []
    for pattern in INLINE_COMMA_PATTERNS:
        for m in pattern.finditer(text):
            translit = clean_text(m.group(1))
            translation = clean_text(m.group(2))
            if not is_bad_transliteration(translit) and not is_bad_translation(translation):
                pairs.append({
                    'transliteration': translit,
                    'translation': translation,
                    'source': 'inline_comma',
                    'pdf_name': pdf_name,
                })
    return pairs

# ========== Pattern 2: quote_paren ==========
# 例: 'English translation' (Akkadian transliteration)

QUOTE_PAREN_PATTERN = re.compile(
    r"['\u2018\u2019\u201c]([A-Z][^'\u2019\u201d]{10,300})['\u2019\u201d]\s*"
    r"\(([a-z]+-[a-z\-]+[^)]{5,200})\)",
    re.IGNORECASE
)

def extract_quote_paren(text, pdf_name):
    pairs = []
    for m in QUOTE_PAREN_PATTERN.finditer(text):
        translation = clean_text(m.group(1))
        translit = clean_text(m.group(2))
        if not is_bad_transliteration(translit) and not is_bad_translation(translation):
            pairs.append({
                'transliteration': translit,
                'translation': translation,
                'source': 'quote_paren',
                'pdf_name': pdf_name,
            })
    return pairs

# ========== Pattern 3: parallel (Larsen 2010 スタイル) ==========
# ページの前半がAkkadian、後半が英語翻訳

# Akkadianから英語へのトランジション検出
# 行番号マーカー: 数字のみの行、"e.", "rev.", "r.", "l.e."
LINE_NUM_RE = re.compile(r'^(\d{1,3}|e\.|r\.|rev\.?|l\.e\.)$')

def find_parallel_split(text):
    """
    テキストをAkkadian部分と英語部分に分割する分割点を返す
    戻り値: (akkadian_text, english_text) or None
    """
    lines = text.split('\n')

    # 行番号マーカーの連続（最後の行番号マーカーの後が英語翻訳の開始）
    # 戦略: 行番号マーカーのブロック(3個以上)を見つけ、その後を英語とする

    line_num_positions = []
    for i, line in enumerate(lines):
        if LINE_NUM_RE.match(line.strip()):
            line_num_positions.append(i)

    if not line_num_positions:
        return None

    # 最後の行番号ブロックを見つける
    last_block_end = -1
    block_count = 0
    for i in range(len(line_num_positions) - 1, -1, -1):
        pos = line_num_positions[i]
        if i > 0 and line_num_positions[i] - line_num_positions[i-1] <= 3:
            block_count += 1
        else:
            if block_count >= 2:
                last_block_end = pos
                break
            block_count = 1

    if last_block_end < 0:
        # フォールバック: 最後の行番号マーカーを使用
        last_block_end = line_num_positions[-1]

    # 英語部分の開始を探す
    eng_start = last_block_end + 1
    while eng_start < len(lines) and (not lines[eng_start].strip() or LINE_NUM_RE.match(lines[eng_start].strip())):
        eng_start += 1

    if eng_start >= len(lines):
        return None

    # 英語部分の最初の行が英語文として妥当か確認
    first_eng_line = lines[eng_start].strip()
    if len(first_eng_line) < 10:
        return None

    # Akkadian部分と英語部分
    akk_lines = lines[:last_block_end]
    eng_lines = lines[eng_start:]

    # "Notes:" 以降を除去
    eng_end = len(eng_lines)
    for j, line in enumerate(eng_lines):
        if re.match(r'^(Notes?:|Comment:|N\.B\.|NOTES)', line.strip()):
            eng_end = j
            break

    akkadian = '\n'.join(l for l in akk_lines if l.strip() and not LINE_NUM_RE.match(l.strip()))
    english = '\n'.join(eng_lines[:eng_end])

    return akkadian, english

def extract_parallel(text, pdf_name):
    pairs = []
    result = find_parallel_split(text)
    if result is None:
        return pairs

    akkadian, english = result
    akkadian = clean_text(akkadian)
    english = clean_text(english)

    # 品質チェック
    if len(akkadian) < 50 or len(english) < 50:
        return pairs

    # AkkadianにAkkadianシラブルが含まれるか
    if not re.search(r'[a-z]+-[a-z]+', akkadian.lower()):
        return pairs

    # 英語部分が英語らしいか
    english_words = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'are', 'was',
                    'have', 'has', 'he', 'she', 'they', 'we', 'you', 'it',
                    'this', 'that', 'with', 'from', 'for', 'his', 'her', 'not',
                    'silver', 'shekels', 'minas', 'son', 'copper', 'tin', 'mina'}
    eng_lower_words = set(english.lower().split())
    common = english_words & eng_lower_words
    if len(common) < 3:
        return pairs

    pairs.append({
        'transliteration': akkadian,
        'translation': english,
        'source': 'parallel',
        'pdf_name': pdf_name,
    })
    return pairs

# ========== Pattern 4: interlinear (AKT 5 スタイル) ==========
# アッカド語行 → 英語翻訳行 の交互

SKIP_LINES = {'e.', 'r.', 'rev.', 'l.e.', 'rev', 'e', 'obv.', 'obv', 'l.e'}

def is_akkadian_line_strict(line):
    """厳密なAkkadian行判定"""
    line = line.strip()
    if not line or len(line) < 3:
        return False
    if LINE_NUM_RE.match(line):
        return False
    # ハイフン付きシラブルが必要
    if not re.search(r'\b[a-zA-ZßÍÎÀÁÂÃÄÅÆàáâãäåæ]{2,5}-[a-zA-ZßÍÎÀÁÂÃÄÅÆàáâãäåæ]{2,5}\b', line):
        # Sumerianロゴグラム（全大文字）が含まれている場合はOK
        if not re.search(r'\b(DUMU|KÙ|GÍN|MA|NA|IM|AN|BI|ZI|ŠA|TÚG|GIN|BABBAR|URUDU|AN\.NA|KÙ\.B|IGI)\b', line):
            return False
    # 英語の一般単語が多い場合はFalse
    words = line.lower().split()
    english_common = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'are', 'was', 'were',
                      'have', 'has', 'he', 'she', 'they', 'we', 'you', 'it', 'that',
                      'this', 'but', 'not', 'with', 'from', 'for', 'his', 'her', 'if',
                      'then', 'when', 'who', 'which', 'by', 'at', 'on', 'or', 'so',
                      'thus', 'say', 'says', 'let', 'son', 'mina', 'silver', 'shekels'}
    en_count = sum(1 for w in words if w in english_common)
    if len(words) >= 3 and en_count / len(words) > 0.4:
        return False
    return True

def is_english_translation_line(line):
    """英語翻訳行かどうか判定"""
    line = line.strip()
    if not line or len(line) < 5:
        return False
    if LINE_NUM_RE.match(line):
        return False
    if line in SKIP_LINES:
        return False
    # ページヘッダー的なものを除外
    if re.match(r'^(Notes?:|Comment:|THE |Chapter |Introduction)', line):
        return False
    # 数字のみ、ページ番号
    if re.match(r'^\d+$', line):
        return False
    # 英語的な単語を含む
    words = line.lower().split()
    english_common = {'the', 'and', 'to', 'of', 'a', 'in', 'is', 'are', 'was', 'were',
                      'have', 'has', 'he', 'she', 'they', 'we', 'you', 'it', 'that',
                      'this', 'but', 'not', 'with', 'from', 'for', 'his', 'her', 'if',
                      'then', 'when', 'who', 'which', 'by', 'at', 'on', 'or', 'so',
                      'thus', 'say', 'says', 'let', 'son', 'mina', 'silver', 'shekels',
                      'sealed', 'paid', 'owes', 'brought', 'sent', 'given', 'took',
                      'tin', 'copper', 'gold', 'minas', 'shekel'}
    en_count = sum(1 for w in words if w in english_common)
    if en_count >= 1 and len(words) >= 2:
        return True
    # 大文字で始まる文
    if len(line) >= 10 and line[0].isupper() and not line.isupper():
        return True
    return False

def extract_interlinear(text, pdf_name):
    """
    AKT5スタイルのインターリニア形式から翻訳ペアを抽出
    複数の行ペアをひとつのタブレット単位に集約する
    """
    lines = text.split('\n')

    # セクション境界を見つける（タブレットヘッダー）
    # 例: "Kt 92/k 221 ..." や "7\n" などで新しいタブレットが始まる

    # アッカド語行と英語行のペアを収集
    line_pairs = []  # [(akkadian, english), ...]

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # スキップ条件
        if not line or LINE_NUM_RE.match(line) or line in SKIP_LINES:
            i += 1
            continue

        # セクションヘッダーをスキップ
        if re.match(r'^(Notes?:|Comment:|THE |Chapter |N\.B\.|Bibliography|Photo)', line, re.IGNORECASE):
            i += 1
            continue

        # Akkadian行かどうか
        if is_akkadian_line_strict(line):
            # 次の行（行番号をスキップして）を英語行として取得
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or
                  LINE_NUM_RE.match(lines[j].strip()) or
                  lines[j].strip() in SKIP_LINES):
                j += 1

            if j < len(lines) and is_english_translation_line(lines[j].strip()):
                line_pairs.append((line, lines[j].strip()))
                i = j + 1
                continue

        i += 1

    if len(line_pairs) < 3:
        return []

    # タブレット単位に集約: ページ全体で1ペア（または複数タブレットがあれば分割）
    # 簡易版: ページ全体をひとつのペアに
    all_akkadian = '\n'.join(pair[0] for pair in line_pairs)
    all_english = '\n'.join(pair[1] for pair in line_pairs)

    if len(all_akkadian) < 50 or len(all_english) < 50:
        return []

    return [{
        'transliteration': all_akkadian,
        'translation': all_english,
        'source': 'interlinear',
        'pdf_name': pdf_name,
    }]

# ========== 重複除去 ==========

def dedup_pairs(pairs):
    """重複ペアを除去"""
    seen = set()
    result = []
    for p in pairs:
        key = (p['transliteration'][:100], p['translation'][:100])
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result

def apply_length_filter(pairs):
    """
    最低長さフィルタ:
    - inline_comma: 翻字 >= 15文字、翻訳 >= 8文字
    - parallel/interlinear: 翻字 >= 30文字、翻訳 >= 30文字（longer text required）
    """
    result = []
    for p in pairs:
        t_len = len(p['transliteration'])
        e_len = len(p['translation'])
        if p['source'] == 'inline_comma':
            if t_len >= 15 and e_len >= 8:
                result.append(p)
        elif p['source'] in ('parallel', 'interlinear'):
            if t_len >= 30 and e_len >= 30:
                result.append(p)
        else:
            if t_len >= 10 and e_len >= 8:
                result.append(p)
    return result

def filter_section_headings(pairs):
    """
    章見出しが翻字に混入しているケースをフィルタ
    例: "Iddin-abum's death xxx" の最初にセクション名がある
    """
    section_heading_re = re.compile(
        r"^(Iddin-abum's|Salim-A|LETTERS FROM|Chapter |Introduction|INTRODUCTION|"
        r"Appendix|Abbreviations|Bibliography|Index|Table of|List of|Contents)"
    )
    result = []
    for p in pairs:
        t = p['transliteration'].strip()
        if section_heading_re.match(t):
            continue
        result.append(p)
    return result

# ========== メイン処理 ==========

def main():
    input_csv = 'output/qualifying_en_dedup.csv'
    output_csv = 'output/claude_direct_extracted_v2.csv'
    stats_json = 'output/extraction_stats_v2.json'

    # ソース別の統計
    stats = defaultdict(int)
    all_pairs = []

    # 除外PDFリスト（誤抽出が多いもの）
    EXCLUDED_PDF_PATTERNS = [
        'Abbreviations for AfO',
        'Abk',                    # Abkürzungen_gesamt (abbreviations list) - any encoding
        'NABU 1987',              # NABU short notes - mostly non-translation content
        'CAD (N-Z)',              # CAD dictionary - complex format
        'Kraus et al - Altbabylonische',  # Old Babylonian (not OA), editorial notes only
    ]

    def is_excluded_pdf(pdf):
        return any(p in pdf for p in EXCLUDED_PDF_PATTERNS)

    # Larsen 2010 と AKT 5 などの並列/インターリニア対象PDF
    # 注意: 学術研究書（1967, 1976）は除外し、タブレット版（2010, 2002）のみ
    parallel_pdfs = [
        'Larsen 2010',    # Archive of Šalim-Aššur Family - tablet edition
        'Larsen 2002',    # Aššur-nada Archive - tablet edition
    ]
    interlinear_pdfs = [
        'AKT 5',
        'AKT 6',
        'AKT 7',
        'Veenhof, Klaas R. - The Archive of Kuliya',
    ]

    def is_parallel_pdf(pdf):
        return any(p in pdf for p in parallel_pdfs)

    def is_interlinear_pdf(pdf):
        return any(p in pdf for p in interlinear_pdfs)

    total_pages = 0

    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            total_pages += 1
            pdf = row['pdf_name']

            # 除外PDFはスキップ
            if is_excluded_pdf(pdf):
                continue

            # CSVに\nがエスケープ文字列として保存されている場合の修正
            text = row['page_text'].replace('\\n', '\n').replace('\\t', '\t')

            # 全ページにPattern1, 2を適用
            p1 = extract_inline_comma(text, pdf)
            p2 = extract_quote_paren(text, pdf)
            all_pairs.extend(p1)
            all_pairs.extend(p2)
            stats['inline_comma'] += len(p1)
            stats['quote_paren'] += len(p2)

            # 特定PDFにPattern3 (parallel) を適用
            if is_parallel_pdf(pdf):
                p3 = extract_parallel(text, pdf)
                all_pairs.extend(p3)
                stats['parallel'] += len(p3)

            # 特定PDFにPattern4 (interlinear) を適用
            if is_interlinear_pdf(pdf):
                p4 = extract_interlinear(text, pdf)
                all_pairs.extend(p4)
                stats['interlinear'] += len(p4)

    # 重複除去
    all_pairs = dedup_pairs(all_pairs)

    # 長さフィルタ
    all_pairs = apply_length_filter(all_pairs)

    # 章見出しフィルタ
    all_pairs = filter_section_headings(all_pairs)

    # 統計
    pdf_counts = defaultdict(int)
    source_counts = defaultdict(int)
    for p in all_pairs:
        pdf_counts[p['pdf_name'][:80]] += 1
        source_counts[p['source']] += 1

    stats['total'] = len(all_pairs)
    stats['total_pages'] = total_pages
    stats['source_counts'] = dict(source_counts)
    stats['top_pdfs'] = sorted(pdf_counts.items(), key=lambda x: -x[1])[:20]

    # CSV出力（先に保存）
    with open(output_csv, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['transliteration', 'translation', 'source', 'pdf_name'])
        writer.writeheader()
        writer.writerows(all_pairs)

    # 統計保存
    with open(stats_json, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # 結果をファイルに書き出し（Windowsのcp932問題を回避）
    report_lines = [
        f'Total pages processed: {total_pages}',
        f'Total pairs: {len(all_pairs)}',
        '',
        'Source breakdown:',
    ]
    for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        report_lines.append(f'  {src}: {count}')
    report_lines.append('')
    report_lines.append('Top 20 PDFs:')
    for pdf, count in sorted(pdf_counts.items(), key=lambda x: -x[1])[:20]:
        report_lines.append(f'  {count}: {pdf[:70]}')

    with open('output/extraction_report_v2.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))

    print(f'Saved: {output_csv} ({len(all_pairs)} pairs)')
    print(f'Report: output/extraction_report_v2.txt')
    print(f'Stats: {stats_json}')

if __name__ == '__main__':
    main()
