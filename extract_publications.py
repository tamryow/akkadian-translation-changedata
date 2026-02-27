"""
publications.csv からの翻訳ペア抽出モジュール
============================================
【狙い】
- 約880の学術論文(OCR+LLM処理済み)から翻訳ペアを自動抽出
- 上位入賞者(36.5+)はこの作業を手動で40-100時間かけて実施
- ここでは正規表現ベースの自動抽出で効率化

【publications.csvの構造】
- pdf_name: 論文名
- page: ページ番号
- page_text: OCRテキスト（ドイツ語・英語の学術論文）
- has_akkadian: アッカド語を含むかどうか

【抽出戦略】
学術論文では翻訳が以下のパターンで出現:
1. 番号付き行翻訳: "1. um-ma a-na..." → "Say to..."
2. インライン翻訳: "the word X (= "meaning")"
3. ブロック翻訳: 翻字の後に翻訳が続く
4. 引用形式: '...' や "..." で囲まれた翻訳

【注意】
- 554MBの大きなファイル → メモリ64GBなら問題なし
- Kaggle環境(30GB RAM)では chunk processing が必要
- use_publications=False で無効化可能

【使い方】
    from extract_publications import PublicationsExtractor
    extractor = PublicationsExtractor(input_dir="./data")
    pairs = extractor.extract_all()
"""

import os
import re
import json
import warnings
from typing import List, Dict, Tuple, Optional

import pandas as pd
import numpy as np
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


class PublicationsExtractor:
    """
    学術論文PDFのOCRテキストから翻訳ペアを抽出

    抽出パターン:
    1. Transliteration-Translation 対応パターン
    2. 辞書的定義パターン
    3. 行番号付き対訳パターン
    """

    def __init__(self, input_dir: str, chunk_size: int = 100):
        self.pub_path = os.path.join(input_dir, "publications.csv")
        self.chunk_size = chunk_size  # Kaggle用: チャンク処理

        # アッカド語transliterationの特徴パターン
        # ハイフン区切りの音節表記が特徴的
        self.akk_pattern = re.compile(
            r'(?:'
            # 典型的なアッカド語音節パターン（ハイフン連結）
            r'(?:[a-záàâéèêíìîúùûšṣṭḫ]+[-–]){2,}[a-záàâéèêíìîúùûšṣṭḫ]+'
            r'|'
            # シュメログラム（大文字+数字）
            r'[A-ZÁÀÂÉÈÊÍÌÎÚÙÛŠṢṬḪ]+(?:\.[A-ZÁÀÂÉÈÊÍÌÎÚÙÛŠṢṬḪ]+)+'
            r')',
            re.UNICODE
        )

        # 翻訳パターン（英語の翻訳を含む引用）
        self.translation_patterns = [
            # "meaning" or 'meaning' パターン
            re.compile(r'"([^"]{5,200})"', re.UNICODE),
            re.compile(r"'([^']{5,200})'", re.UNICODE),
            # = "meaning" パターン
            re.compile(r'=\s*["\']([^"\']{3,150})["\']', re.UNICODE),
            # "to verb", "the noun" 等の定義的翻訳
            re.compile(r'["\']\s*((?:to |the |a |an |he |she |they |I |we |say |speak )[^"\']{3,150})\s*["\']', re.UNICODE | re.IGNORECASE),
        ]

        # 行番号付き対訳パターン
        # 例: "1  um-ma a-na..."  →  "Say to..."
        self.line_trans_pattern = re.compile(
            r"(\d{1,3}['\"]?)\s+"    # 行番号
            r"((?:[a-záàâéèêíìîúùûšṣṭḫ]+-){2,}[a-záàâéèêíìîúùûšṣṭḫ]+(?:\s+(?:[a-záàâéèêíìîúùûšṣṭḫ]+-)*[a-záàâéèêíìîúùûšṣṭḫ]+)*)",  # transliteration
            re.UNICODE
        )

        # 英語の文パターン（翻訳候補）
        self.english_sentence = re.compile(
            r'[A-Z][a-z]+(?:\s+[a-z]+){3,}[.!?]',  # 英語の文
            re.UNICODE
        )

        # 品質フィルタ: Old Assyrian 関連のキーワード
        self.oa_keywords = {
            "old assyrian", "altassyrisch", "kanesh", "kaneš", "karum",
            "kārum", "merchant", "caravan", "silver", "tin",
            "tablet", "seal", "colony", "trading", "debt",
            "mina", "shekel", "talent", "textile",
            "anatolian", "cappadocian", "cappadocia",
        }

    def extract_all(self, max_pages: int = None, filter_oa: bool = True) -> pd.DataFrame:
        """
        全ページから翻訳ペアを抽出

        Parameters:
            max_pages: 処理する最大ページ数（None=全て）
            filter_oa: Old Assyrian関連の論文のみに絞るか

        Returns:
            DataFrame with columns: transliteration, translation, source, pdf_name
        """
        if not os.path.exists(self.pub_path):
            print(f"File not found: {self.pub_path}")
            return pd.DataFrame(columns=["transliteration", "translation", "source", "pdf_name"])

        print(f"Loading publications.csv...")
        all_pairs = []

        # 総行数を推定（プログレスバー用）
        estimated_chunks = None
        try:
            # ファイルサイズから概算
            file_size = os.path.getsize(self.pub_path)
            estimated_chunks = max(1, file_size // (self.chunk_size * 500))  # 概算
        except Exception:
            pass

        # チャンク読み込み（メモリ効率化）
        chunks = pd.read_csv(self.pub_path, chunksize=self.chunk_size)
        total_pages = 0
        filtered_pages = 0

        pbar = tqdm(chunks, desc="Reading publications", total=estimated_chunks, unit="chunk")
        for chunk_idx, chunk in enumerate(pbar):
            if max_pages and total_pages >= max_pages:
                break

            for _, row in chunk.iterrows():
                if max_pages and total_pages >= max_pages:
                    break

                total_pages += 1
                page_text = str(row.get("page_text", ""))
                pdf_name = str(row.get("pdf_name", ""))
                has_akkadian = row.get("has_akkadian", False)

                # フィルタ: アッカド語を含むページのみ
                if not has_akkadian and has_akkadian != True:
                    continue

                # Old Assyrian フィルタ
                if filter_oa:
                    text_lower = (page_text + " " + pdf_name).lower()
                    if not any(kw in text_lower for kw in self.oa_keywords):
                        continue

                filtered_pages += 1

                # ペア抽出
                pairs = self._extract_from_page(page_text, pdf_name)
                all_pairs.extend(pairs)

            pbar.set_postfix(
                pages=total_pages,
                filtered=filtered_pages,
                pairs=len(all_pairs)
            )
        pbar.close()

        print(f"\nTotal pages processed: {total_pages}")
        print(f"Total pairs extracted: {len(all_pairs)}")

        if not all_pairs:
            return pd.DataFrame(columns=["transliteration", "translation", "source", "pdf_name"])

        result = pd.DataFrame(all_pairs)

        # 重複除去
        before = len(result)
        result = result.drop_duplicates(subset=["transliteration", "translation"])
        print(f"After dedup: {len(result)} pairs (removed {before - len(result)})")

        # 品質フィルタ
        result = self._quality_filter(result)
        print(f"After quality filter: {len(result)} pairs")

        return result

    def _extract_from_page(self, text: str, pdf_name: str) -> List[Dict]:
        """単一ページからペアを抽出"""
        pairs = []

        if not text or len(text) < 50:
            return pairs

        # 方法1: インライン翻訳パターン
        pairs.extend(self._extract_inline_translations(text, pdf_name))

        # 方法2: 行番号付き対訳
        pairs.extend(self._extract_line_translations(text, pdf_name))

        # 方法3: ブロック翻訳（transliteration後に翻訳が続く）
        pairs.extend(self._extract_block_translations(text, pdf_name))

        return pairs

    def _extract_inline_translations(self, text: str, pdf_name: str) -> List[Dict]:
        """
        インライン翻訳の抽出
        パターン: akkadian-word (= "English meaning")
        """
        pairs = []

        # "= meaning" パターン
        for match in re.finditer(
            r'((?:[a-záàâéèêíìîúùûšṣṭḫ]+-)+[a-záàâéèêíìîúùûšṣṭḫ]+)\s*'
            r'(?:=|means?|i\.e\.|")\s*'
            r'["\']([^"\']{3,100})["\']',
            text, re.UNICODE | re.IGNORECASE
        ):
            akk = match.group(1).strip()
            eng = match.group(2).strip()
            if self._is_valid_akkadian(akk) and self._is_valid_english(eng):
                pairs.append({
                    "transliteration": akk,
                    "translation": eng,
                    "source": "pub_inline",
                    "pdf_name": pdf_name
                })

        return pairs

    def _extract_line_translations(self, text: str, pdf_name: str) -> List[Dict]:
        """
        行番号付き対訳の抽出
        学術論文では行ごとに翻字→翻訳が並ぶことが多い
        """
        pairs = []
        lines = text.split('\n')

        # 連続する行でtransliteration→translationのペアを探す
        i = 0
        while i < len(lines) - 1:
            line = lines[i].strip()

            # アッカド語transliterationの行を検出
            akk_matches = self.akk_pattern.findall(line)
            if akk_matches and len(' '.join(akk_matches)) > 10:
                # 次の行が英語翻訳かチェック
                next_line = lines[i + 1].strip() if i + 1 < len(lines) else ""

                if self._is_valid_english(next_line) and len(next_line) > 15:
                    # 行番号を除去
                    akk_text = re.sub(r'^\d+[\'"]?\s+', '', line).strip()
                    eng_text = re.sub(r'^\d+[\'"]?\s+', '', next_line).strip()

                    if len(akk_text) > 5 and len(eng_text) > 10:
                        pairs.append({
                            "transliteration": akk_text,
                            "translation": eng_text,
                            "source": "pub_line",
                            "pdf_name": pdf_name
                        })
                    i += 2
                    continue
            i += 1

        return pairs

    def _extract_block_translations(self, text: str, pdf_name: str) -> List[Dict]:
        """
        ブロック翻訳の抽出
        パターン: transliterationブロック + "Translation:" ラベル + 翻訳ブロック
        """
        pairs = []

        # "Translation:" or "Übersetzung:" ラベルで分割
        blocks = re.split(
            r'(?:Translation|Übersetzung|Translat(?:ion|e))\s*[:：]\s*',
            text, flags=re.IGNORECASE
        )

        if len(blocks) < 2:
            return pairs

        for i in range(len(blocks) - 1):
            # 前のブロックからtransliteration抽出
            pre_block = blocks[i]
            post_block = blocks[i + 1]

            # 最後のアッカド語テキスト部分を取得
            akk_lines = []
            for line in reversed(pre_block.split('\n')):
                line = line.strip()
                if self.akk_pattern.search(line):
                    akk_lines.insert(0, line)
                elif akk_lines:
                    break

            if not akk_lines:
                continue

            # 翻訳テキストの取得（最初の段落）
            eng_lines = []
            for line in post_block.split('\n'):
                line = line.strip()
                if not line:
                    if eng_lines:
                        break
                    continue
                if self._is_valid_english(line):
                    eng_lines.append(line)
                elif eng_lines:
                    break

            if akk_lines and eng_lines:
                akk_text = ' '.join(akk_lines)
                eng_text = ' '.join(eng_lines)

                # 行番号を除去
                akk_text = re.sub(r'^\d+[\'"]?\s+', '', akk_text).strip()

                if len(akk_text) > 10 and len(eng_text) > 15:
                    pairs.append({
                        "transliteration": akk_text,
                        "translation": eng_text,
                        "source": "pub_block",
                        "pdf_name": pdf_name
                    })

        return pairs

    def _is_valid_akkadian(self, text: str) -> bool:
        """アッカド語transliterationの妥当性チェック"""
        if not text or len(text) < 3:
            return False
        # ハイフン区切りの音節が含まれるか
        if '-' not in text and '.' not in text:
            return False
        # 数字だけでないか
        if text.replace('-', '').replace('.', '').isdigit():
            return False
        return True

    def _is_valid_english(self, text: str) -> bool:
        """英語テキストの妥当性チェック"""
        if not text or len(text) < 5:
            return False
        # 英語のアルファベットが含まれるか
        alpha_ratio = sum(1 for c in text if c.isalpha()) / max(1, len(text))
        if alpha_ratio < 0.5:
            return False
        # ドイツ語の学術用語を除外（翻訳はドイツ語のことも多い）
        # 英語のみ採用
        german_markers = ['der', 'die', 'das', 'und', 'ist', 'von', 'mit', 'zur', 'für']
        words = text.lower().split()
        german_count = sum(1 for w in words if w in german_markers)
        if len(words) > 3 and german_count / len(words) > 0.3:
            return False
        return True

    def _quality_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """品質フィルタリング"""
        # 長さフィルタ
        mask = (
            (df["transliteration"].str.len() > 3) &
            (df["translation"].str.len() > 5) &
            (df["transliteration"].str.len() < 2000) &
            (df["translation"].str.len() < 2000)
        )
        return df[mask].reset_index(drop=True)


# ============================================
# Published Texts からの追加データ抽出
# ============================================
class PublishedTextsExtractor:
    """
    published_texts.csv から翻訳ペアを抽出

    transliteration列 + AICC_translation列が両方あるレコードを使用
    ただし AICC_translationの品質は低い可能性あり（機械翻訳ベース）
    """

    def __init__(self, input_dir: str):
        self.path = os.path.join(input_dir, "published_texts.csv")

    def extract(self, min_translit_len: int = 20, min_translation_len: int = 10) -> pd.DataFrame:
        if not os.path.exists(self.path):
            print(f"File not found: {self.path}")
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        print("Loading published_texts.csv...")
        df = pd.read_csv(self.path)
        print(f"Total published texts: {len(df)}")

        # transliteration と AICC_translation の両方があるレコード
        valid = df[
            df["transliteration"].notna() &
            (df["transliteration"].str.len() > min_translit_len) &
            df["AICC_translation"].notna()
        ].copy()

        # AICC_translationが数値のみ（IDなど）のものを除外
        valid = valid[~valid["AICC_translation"].astype(str).str.match(r'^\d+$')]
        # URLのみのものを除外
        valid = valid[~valid["AICC_translation"].astype(str).str.startswith('http')]
        # 短すぎるものを除外
        valid = valid[valid["AICC_translation"].astype(str).str.len() > min_translation_len]

        print(f"Published texts with valid transliteration + AICC_translation: {len(valid)}")

        if len(valid) == 0:
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        result = pd.DataFrame({
            "transliteration": valid["transliteration"].values,
            "translation": valid["AICC_translation"].astype(str).values,
            "source": "published_texts"
        })

        return result


# ============================================
# LLM / Claude API 共通ユーティリティ
# ============================================
def _parse_json_response(response: str) -> List[Dict]:
    """LLM / API レスポンスから JSON 配列を抽出（共通ユーティリティ）"""
    try:
        pairs = json.loads(response)
        if isinstance(pairs, list):
            return [p for p in pairs if "transliteration" in p and "translation" in p]
    except json.JSONDecodeError:
        pass

    json_match = re.search(r'\[[\s\S]*?\]', response)
    if json_match:
        try:
            pairs = json.loads(json_match.group())
            if isinstance(pairs, list):
                return [p for p in pairs if "transliteration" in p and "translation" in p]
        except json.JSONDecodeError:
            pass

    return []


# ============================================
# LLM ベースの翻訳ペア抽出
# ============================================
class LLMPublicationsExtractor:
    """
    LLM（Qwen2.5-7B等）を使ってpublications.csvから翻訳ペアを抽出

    【正規表現版との違い】
    - 文脈を理解して翻訳ペアを識別
    - OCRノイズに対してロバスト
    - 翻訳の質を判定可能

    【要件】
    - ローカルPC: 64GB RAM + GPU 16GB VRAM
    - pip install transformers torch accelerate
    - Qwen2.5-7B-Instruct: 約14GB VRAM (FP16)
    - 処理時間: 2-4時間（全ページ）

    【使い方】
    extractor = LLMPublicationsExtractor(input_dir="./data", model_name="Qwen/Qwen2.5-7B-Instruct")
    pairs = extractor.extract_all()
    pairs.to_csv("llm_extracted_pairs.csv", index=False)
    """

    SYSTEM_PROMPT = (
        "You are an expert in Akkadian cuneiform studies. "
        "Your task is to extract Akkadian transliteration and English translation pairs "
        "from academic publications about Old Assyrian texts."
    )

    EXTRACTION_PROMPT = """Analyze the following page from an academic publication about Akkadian texts.
Extract ALL pairs of Akkadian transliteration and their English translations.

Akkadian transliteration looks like: hyphenated syllables (e.g., "um-ma a-na-ku-ma", "KÙ.BABBAR")
English translations look like regular English sentences.

Return ONLY a JSON array. Each element should have:
- "transliteration": the Akkadian transliteration text
- "translation": the English translation

If no valid pairs are found, return an empty array: []

Example output:
[{"transliteration": "um-ma a-na-ku-ma", "translation": "Thus I spoke"}]

Page text:
---
{page_text}
---

Return JSON array only:"""

    def __init__(self, input_dir: str, model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                 chunk_size: int = 100, max_text_len: int = 3000):
        self.pub_path = os.path.join(input_dir, "publications.csv")
        self.model_name = model_name
        self.chunk_size = chunk_size
        self.max_text_len = max_text_len  # ページテキストの最大長（トークン節約）
        self.model = None
        self.tokenizer = None

        # Old Assyrian キーワード
        self.oa_keywords = {
            "old assyrian", "altassyrisch", "kanesh", "kaneš", "karum",
            "kārum", "merchant", "caravan", "silver", "tin",
            "tablet", "seal", "colony", "trading", "debt",
            "anatolian", "cappadocian", "cappadocia",
        }

    def _load_model(self):
        """LLMの読み込み"""
        if self.model is not None:
            return

        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
        except ImportError:
            raise ImportError(
                "transformers and torch are required for LLM extraction. "
                "Install with: pip install transformers torch accelerate"
            )

        print(f"Loading LLM: {self.model_name}")
        print("This may take a few minutes...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()
        print(f"LLM loaded successfully on {next(self.model.parameters()).device}")

    def _extract_from_page_llm(self, page_text: str) -> List[Dict]:
        """LLMを使って1ページからペアを抽出"""
        import torch

        # テキスト長制限
        if len(page_text) > self.max_text_len:
            page_text = page_text[:self.max_text_len]

        prompt = self.EXTRACTION_PROMPT.format(page_text=page_text)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, max_new_tokens=1024, temperature=0.1,
                do_sample=False, top_p=1.0
            )

        # 入力部分を除去
        generated = outputs[0][inputs.input_ids.shape[-1]:]
        response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        # JSONパース（モジュールレベル共通関数を使用）
        pairs = _parse_json_response(response)
        return pairs

    def extract_all(self, max_pages: int = None, filter_oa: bool = True) -> pd.DataFrame:
        """全ページからLLMで翻訳ペアを抽出"""
        if not os.path.exists(self.pub_path):
            print(f"File not found: {self.pub_path}")
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        self._load_model()

        all_pairs = []
        total_pages = 0
        processed_pages = 0

        chunks = pd.read_csv(self.pub_path, chunksize=self.chunk_size)

        pbar = tqdm(chunks, desc="LLM Extracting", unit="chunk")
        for chunk in pbar:
            if max_pages and total_pages >= max_pages:
                break

            for _, row in chunk.iterrows():
                if max_pages and total_pages >= max_pages:
                    break

                total_pages += 1
                page_text = str(row.get("page_text", ""))
                pdf_name = str(row.get("pdf_name", ""))
                has_akkadian = row.get("has_akkadian", False)

                if not has_akkadian:
                    continue

                if filter_oa:
                    text_lower = (page_text + " " + pdf_name).lower()
                    if not any(kw in text_lower for kw in self.oa_keywords):
                        continue

                if len(page_text) < 100:
                    continue

                processed_pages += 1

                try:
                    pairs = self._extract_from_page_llm(page_text)
                    for p in pairs:
                        p["source"] = "llm_extraction"
                        p["pdf_name"] = pdf_name
                    all_pairs.extend(pairs)
                except Exception as e:
                    pass  # LLMエラーはスキップ

                pbar.set_postfix(
                    processed=processed_pages,
                    pairs=len(all_pairs)
                )

        pbar.close()

        print(f"\nTotal pages: {total_pages}, Processed: {processed_pages}")
        print(f"Total LLM-extracted pairs: {len(all_pairs)}")

        if not all_pairs:
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        result = pd.DataFrame(all_pairs)
        result = result.drop_duplicates(subset=["transliteration", "translation"])

        # 品質フィルタ
        result = result[
            (result["transliteration"].str.len() > 5) &
            (result["translation"].str.len() > 5) &
            (result["transliteration"].str.len() < 2000) &
            (result["translation"].str.len() < 2000)
        ].reset_index(drop=True)

        print(f"After filtering: {len(result)} pairs")
        return result


# ============================================
# Claude API ベースの翻訳ペア抽出
# ============================================
class ClaudeAPIExtractor:
    """
    Claude API（Haiku/Sonnet）を使って publications.csv から翻訳ペアを抽出。
    LLMPublicationsExtractor と同一インターフェースで使用可能（GPU 不要）。

    【要件】
    - pip install anthropic
    - 環境変数: ANTHROPIC_API_KEY

    【コスト目安（has_akkadian 対象ページ全量 ~44,000 ページ処理時）】
    - claude-3-5-haiku-20241022: 通常 ~$100 / Batch API ~$50
    - claude-3-5-sonnet-20241022: 通常 ~$380 / Batch API ~$190
    - 1,000 ページ試行 : Haiku ~$2.2 / Sonnet ~$8.4

    【Batch API について】
    - use_batch_api=True でコスト 50% 削減（非同期処理）
    - 処理完了まで 1〜24 時間かかる場合あり
    - 最大 10,000 リクエスト / バッチ（自動分割）

    【使い方】
    extractor = ClaudeAPIExtractor("./data", model_name="claude-3-5-haiku-20241022")
    pairs = extractor.extract_all(max_pages=1000)
    pairs.to_csv("claude_extracted_pairs.csv", index=False)
    """

    SYSTEM_PROMPT = (
        "You are an expert in Akkadian cuneiform studies. "
        "Your task is to extract Akkadian transliteration and English translation pairs "
        "from academic publications about Old Assyrian texts."
    )

    EXTRACTION_PROMPT = """Analyze the following page from an academic publication about Akkadian texts.
Extract ALL pairs of Akkadian transliteration and their English translations.

Akkadian transliteration looks like: hyphenated syllables (e.g., "um-ma a-na-ku-ma", "KÙ.BABBAR")
English translations look like regular English sentences.

Return ONLY a JSON array. Each element should have:
- "transliteration": the Akkadian transliteration text
- "translation": the English translation

If no valid pairs are found, return an empty array: []

Example output:
[{{"transliteration": "um-ma a-na-ku-ma", "translation": "Thus I spoke"}}]

Page text:
---
{page_text}
---

Return JSON array only:"""

    # コスト単価（$/1M tokens、概算）
    _COST_PER_M_INPUT = {
        "claude-3-5-haiku-20241022": 0.80,
        "claude-3-haiku-20240307": 0.25,
        "claude-3-5-sonnet-20241022": 3.00,
        "claude-3-7-sonnet-20250219": 3.00,
    }
    _COST_PER_M_OUTPUT = {
        "claude-3-5-haiku-20241022": 4.00,
        "claude-3-haiku-20240307": 1.25,
        "claude-3-5-sonnet-20241022": 15.00,
        "claude-3-7-sonnet-20250219": 15.00,
    }

    def __init__(self, input_dir: str, model_name: str = "claude-3-5-haiku-20241022",
                 max_text_len: int = 3000, chunk_size: int = 100,
                 use_batch_api: bool = False):
        self.pub_path = os.path.join(input_dir, "publications.csv")
        self.model_name = model_name
        self.max_text_len = max_text_len
        self.chunk_size = chunk_size
        self.use_batch_api = use_batch_api

        # Old Assyrian キーワード（LLMPublicationsExtractor と共通）
        self.oa_keywords = {
            "old assyrian", "altassyrisch", "kanesh", "kaneš", "karum",
            "kārum", "merchant", "caravan", "silver", "tin",
            "tablet", "seal", "colony", "trading", "debt",
            "anatolian", "cappadocian", "cappadocia",
        }

    def _get_client(self):
        """Anthropic クライアントを取得（API キーは ANTHROPIC_API_KEY 環境変数から）"""
        try:
            import anthropic
        except ImportError:
            raise ImportError(
                "anthropic パッケージが必要です。\n"
                "インストール: pip install anthropic"
            )
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY 環境変数が設定されていません。\n"
                "設定: export ANTHROPIC_API_KEY=sk-ant-..."
            )
        import anthropic
        return anthropic.Anthropic(api_key=api_key)

    def _make_prompt(self, page_text: str) -> str:
        """ページテキストから抽出プロンプトを生成"""
        if len(page_text) > self.max_text_len:
            page_text = page_text[:self.max_text_len]
        return self.EXTRACTION_PROMPT.format(page_text=page_text)

    def _extract_from_page(self, client, page_text: str) -> List[Dict]:
        """1 ページから翻訳ペアを抽出（通常 API）"""
        response = client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": self._make_prompt(page_text)}],
        )
        return _parse_json_response(response.content[0].text)

    def _estimate_cost(self, n_pages: int) -> float:
        """処理ページ数からコスト推定（USD）"""
        # 1 ページ当たり平均 ~1500 input + ~200 output tokens
        input_cost = (n_pages * 1500 / 1_000_000) * \
            self._COST_PER_M_INPUT.get(self.model_name, 1.0)
        output_cost = (n_pages * 200 / 1_000_000) * \
            self._COST_PER_M_OUTPUT.get(self.model_name, 5.0)
        total = input_cost + output_cost
        if self.use_batch_api:
            total *= 0.5  # Batch API は 50% 割引
        return total

    def _run_batch(self, client, pages: List[Tuple[str, str]]) -> List[Dict]:
        """
        Batch API で複数ページをまとめて処理（50% コスト削減）
        pages: [(page_text, pdf_name), ...]
        """
        import time as _time

        print(f"  Creating batch with {len(pages)} pages...")
        requests = [
            {
                "custom_id": f"page_{i}",
                "params": {
                    "model": self.model_name,
                    "max_tokens": 1024,
                    "system": self.SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": self._make_prompt(pt)}],
                },
            }
            for i, (pt, _) in enumerate(pages)
        ]

        batch = client.messages.batches.create(requests=requests)
        print(f"  Batch ID: {batch.id}  (initial status: {batch.processing_status})")
        print("  Waiting for completion (polling every 60s)...")

        while batch.processing_status == "in_progress":
            _time.sleep(60)
            batch = client.messages.batches.retrieve(batch.id)
            counts = batch.request_counts
            print(
                f"  [{batch.processing_status}] "
                f"succeeded={counts.succeeded} "
                f"errored={counts.errored} "
                f"processing={counts.processing}"
            )

        print("  Batch ended. Collecting results...")
        all_pairs: List[Dict] = []
        for result in client.messages.batches.results(batch.id):
            idx = int(result.custom_id.split("_")[1])
            _, pdf_name = pages[idx]
            if result.result.type == "succeeded":
                pairs = _parse_json_response(result.result.message.content[0].text)
                for p in pairs:
                    p["source"] = "claude_extraction"
                    p["pdf_name"] = pdf_name
                all_pairs.extend(pairs)

        return all_pairs

    def extract_all(self, max_pages: int = None, filter_oa: bool = True) -> pd.DataFrame:
        """
        全ページを処理して翻訳ペアを返す。
        LLMPublicationsExtractor.extract_all() と同一シグネチャ。
        """
        if not os.path.exists(self.pub_path):
            print(f"File not found: {self.pub_path}")
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        client = self._get_client()
        mode_label = "Batch API (50% discount)" if self.use_batch_api else "Standard API"
        print(f"Claude API Extractor: {self.model_name} [{mode_label}]")

        all_pairs: List[Dict] = []
        total_pages = 0
        processed_pages = 0

        # Batch API 用バッファ（最大 10,000 リクエスト / バッチ）
        BATCH_MAX = 10_000
        batch_buffer: List[Tuple[str, str]] = []  # (page_text, pdf_name)

        chunks = pd.read_csv(self.pub_path, chunksize=self.chunk_size)
        pbar = tqdm(chunks, desc="Claude Extracting", unit="chunk")

        for chunk in pbar:
            if max_pages and total_pages >= max_pages:
                break

            for _, row in chunk.iterrows():
                if max_pages and total_pages >= max_pages:
                    break

                total_pages += 1
                page_text = str(row.get("page_text", ""))
                pdf_name = str(row.get("pdf_name", ""))
                has_akkadian = row.get("has_akkadian", False)

                if not has_akkadian:
                    continue

                if filter_oa:
                    text_lower = (page_text + " " + pdf_name).lower()
                    if not any(kw in text_lower for kw in self.oa_keywords):
                        continue

                if len(page_text) < 100:
                    continue

                processed_pages += 1

                if self.use_batch_api:
                    batch_buffer.append((page_text, pdf_name))
                    # バッファが上限に達したらフラッシュ
                    if len(batch_buffer) >= BATCH_MAX:
                        pairs = self._run_batch(client, batch_buffer)
                        all_pairs.extend(pairs)
                        batch_buffer = []
                else:
                    try:
                        pairs = self._extract_from_page(client, page_text)
                        for p in pairs:
                            p["source"] = "claude_extraction"
                            p["pdf_name"] = pdf_name
                        all_pairs.extend(pairs)
                    except Exception:
                        pass  # API エラーはスキップして続行

                pbar.set_postfix(processed=processed_pages, pairs=len(all_pairs))

        pbar.close()

        # Batch API 残余バッファを処理
        if self.use_batch_api and batch_buffer:
            print(f"\nProcessing remaining {len(batch_buffer)} pages in final batch...")
            pairs = self._run_batch(client, batch_buffer)
            all_pairs.extend(pairs)

        # コスト推計を表示
        estimated_cost = self._estimate_cost(processed_pages)
        batch_note = " (Batch API 50% discount applied)" if self.use_batch_api else ""
        print(f"\nTotal pages: {total_pages}, Processed: {processed_pages}")
        print(f"Total Claude-extracted pairs: {len(all_pairs)}")
        print(f"Estimated cost: ${estimated_cost:.2f} USD{batch_note}")

        if not all_pairs:
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        result = pd.DataFrame(all_pairs)
        result = result.drop_duplicates(subset=["transliteration", "translation"])

        # 品質フィルタ
        result = result[
            (result["transliteration"].str.len() > 5) &
            (result["translation"].str.len() > 5) &
            (result["transliteration"].str.len() < 2000) &
            (result["translation"].str.len() < 2000)
        ].reset_index(drop=True)

        print(f"After filtering: {len(result)} pairs")
        return result


# ============================================
# 統合抽出関数
# ============================================
def extract_additional_data(
    input_dir: str,
    use_publications: bool = True,
    use_published_texts: bool = True,
    use_llm: bool = False,
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct",
    filter_oa: bool = True,
    max_pub_pages: int = None,
) -> pd.DataFrame:
    """
    追加データの統合抽出

    Parameters:
        input_dir: データフォルダのパス
        use_publications: publications.csv からの正規表現ベース抽出 (554MB, メモリ注意)
        use_published_texts: published_texts.csv からの抽出を行うか
        use_llm: LLMベースの抽出を行うか (ローカルPC専用, GPU必要)
        llm_model: 使用するLLMモデル名
        filter_oa: Old Assyrian関連の論文のみに絞るか
        max_pub_pages: publications.csv の処理ページ上限

    Returns:
        DataFrame with transliteration, translation, source columns
    """
    all_data = []

    if use_llm:
        print("=" * 50)
        print(f"LLM Extraction ({llm_model})...")
        print("=" * 50)
        extractor = LLMPublicationsExtractor(input_dir, model_name=llm_model)
        llm_pairs = extractor.extract_all(max_pages=max_pub_pages, filter_oa=filter_oa)
        if len(llm_pairs) > 0:
            all_data.append(llm_pairs[["transliteration", "translation", "source"]])
            print(f"  -> {len(llm_pairs)} pairs from LLM extraction")

    if use_publications:
        print("=" * 50)
        print("Extracting from publications.csv...")
        print("=" * 50)
        extractor = PublicationsExtractor(input_dir)
        pub_pairs = extractor.extract_all(max_pages=max_pub_pages, filter_oa=filter_oa)
        if len(pub_pairs) > 0:
            all_data.append(pub_pairs[["transliteration", "translation", "source"]])
            print(f"  -> {len(pub_pairs)} pairs from publications")

    if use_published_texts:
        print("=" * 50)
        print("Extracting from published_texts.csv...")
        print("=" * 50)
        extractor = PublishedTextsExtractor(input_dir)
        pt_pairs = extractor.extract()
        if len(pt_pairs) > 0:
            all_data.append(pt_pairs)
            print(f"  -> {len(pt_pairs)} pairs from published_texts")

    if not all_data:
        print("No additional data extracted.")
        return pd.DataFrame(columns=["transliteration", "translation", "source"])

    combined = pd.concat(all_data, ignore_index=True)
    combined = combined.drop_duplicates(subset=["transliteration", "translation"])

    print(f"\nTotal additional pairs: {len(combined)}")
    if len(combined) > 0:
        print("Source distribution:")
        print(combined["source"].value_counts())

    return combined


# ============================================
# Standalone execution
# ============================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract translation pairs from publications")
    parser.add_argument("--input_dir", type=str, default="./data",
                        help="Path to data directory")
    parser.add_argument("--output", type=str, default="./additional_pairs.csv",
                        help="Output CSV path")
    parser.add_argument("--no_publications", action="store_true",
                        help="Skip publications.csv (saves memory)")
    parser.add_argument("--no_published_texts", action="store_true",
                        help="Skip published_texts.csv")
    parser.add_argument("--no_oa_filter", action="store_true",
                        help="Don't filter for Old Assyrian content")
    parser.add_argument("--max_pages", type=int, default=None,
                        help="Max pages to process from publications.csv")
    parser.add_argument("--use_llm", action="store_true",
                        help="Use LLM for extraction (requires GPU, local PC only)")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="LLM model name for extraction")

    args = parser.parse_args()

    result = extract_additional_data(
        input_dir=args.input_dir,
        use_publications=not args.no_publications,
        use_published_texts=not args.no_published_texts,
        use_llm=args.use_llm,
        llm_model=args.llm_model,
        filter_oa=not args.no_oa_filter,
        max_pub_pages=args.max_pages,
    )

    if len(result) > 0:
        result.to_csv(args.output, index=False)
        print(f"\nSaved to {args.output}")
    else:
        print("\nNo pairs found.")
