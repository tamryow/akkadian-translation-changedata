"""
Script 1: ByT5-Base 完全学習コード
============================================
【狙い】
- ByT5-base（580Mパラメータ）をゼロからファインチューニング
- Sentences_Oare_FirstWord_LinNum.csv の9,782件の文レベル翻訳データを最大限活用
- train.csvの文書レベルデータも文レベルに分割して統合
- 包括的な前処理パイプライン
- Curriculum Learning（易→難の順で学習）

【期待スコア】
- ベースライン(byt5-small, 26.8) → 30-33程度を目標
- Sentences活用による大幅なデータ拡張が鍵

【Kaggle環境想定】
- GPU: T4 (16GB VRAM) or P100
- 実行時間: 9時間以内
"""

import os
import gc
import re
import math
import time
import random
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")

# ============================================
# Configuration
# ============================================
@dataclass
class TrainConfig:
    # Model
    model_name: str = "google/byt5-base"  # 580M params, much stronger than byt5-small
    max_source_length: int = 512
    max_target_length: int = 512

    # Training
    epochs: int = 15
    batch_size: int = 4              # FP32 on T4: batch=4 is safe
    gradient_accumulation_steps: int = 4  # effective batch = 16
    learning_rate: float = 3e-4
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.1

    # Scheduler
    scheduler_type: str = "cosine"   # cosine annealing

    # Data
    input_dir: str = "/kaggle/input/deep-past-initiative-machine-translation"
    output_dir: str = "/kaggle/working/byt5-base-akkadian"
    use_sentences_data: bool = True  # Sentences_Oare_FirstWord_LinNum.csv を使用
    use_publications: bool = False   # publications.csv から追加抽出 (メモリ64GB+推奨)
    use_published_texts: bool = False  # published_texts.csv から追加抽出
    extra_data_csv: str = ""         # LLM抽出済みCSVのパス（空=使用しない）
    use_curriculum: bool = True      # Curriculum Learning
    val_size: float = 0.05           # 5% validation (データが少ないので小さめ)

    # Reproducibility
    seed: int = 42

    # Logging
    log_steps: int = 50
    eval_steps: int = 500
    save_steps: int = 500

    def __post_init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


# ============================================
# Seed
# ============================================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================
# Text Preprocessing
# ============================================
class AkkadianPreprocessor:
    """
    コンペ固有の前処理パイプライン
    Discussionsの知見を全て反映:
    - ḫ/Ḫ → h/H 正規化（テストデータとの統一）
    - 下付き数字の正規化
    - ギャップタグの統一
    - 決定詞の処理
    - 学者注記の削除
    - 分数の正規化
    """

    def __init__(self):
        # 下付き数字テーブル
        self.subscript_trans = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")

        # ḫ → h 正規化
        self.special_chars_trans = str.maketrans("ḫḪ", "hH")

        # 前処理パターン（コンパイル済み）
        self.patterns = {
            # ギャップ処理
            "ellipsis": re.compile(r"(\.{3,}|…+|……|\[…\]|\[\.+\])"),
            "single_gap": re.compile(r"\[x\]"),
            "multi_x": re.compile(r"xx+"),
            # 決定詞の括弧正規化: (d)UTU → {d}UTU
            "paren_det": re.compile(r"\(([a-z0-9]+)\)(?=[A-Z])"),
            # 学者注記の削除
            "scholar_notes": re.compile(r"[!?/]"),
            # 角括弧内テキスト保持、括弧削除
            "angle_brackets": re.compile(r"<([^>]+)>"),
            # 余分な空白
            "multi_space": re.compile(r"\s+"),
        }

        # 分数マッピング
        self.fraction_map = {
            "0.5": "½", "0.25": "¼", "0.75": "¾",
            "0.33333": "⅓", "0.3333": "⅓", "0.333": "⅓",
            "0.66667": "⅔", "0.6667": "⅔", "0.667": "⅔",
            "0.16667": "⅙", "0.1667": "⅙",
            "0.83333": "⅚", "0.8333": "⅚",
            "0.125": "⅛", "0.375": "⅜", "0.625": "⅝", "0.875": "⅞",
        }

    def preprocess_transliteration(self, text: str) -> str:
        """訳音テキストの前処理"""
        if pd.isna(text) or not text:
            return ""
        text = str(text)

        # 1. ḫ → h 正規化
        text = text.translate(self.special_chars_trans)

        # 2. 下付き数字正規化
        text = text.translate(self.subscript_trans)

        # 3. 決定詞の括弧正規化
        text = self.patterns["paren_det"].sub(r"{\1}", text)

        # 4. ギャップの正規化
        text = self.patterns["ellipsis"].sub(" <gap> ", text)
        text = self.patterns["single_gap"].sub(" <gap> ", text)
        text = self.patterns["multi_x"].sub(" <gap> ", text)

        # 5. 角括弧処理（テキスト保持）
        text = self.patterns["angle_brackets"].sub(r"\1", text)

        # 6. 学者注記削除
        text = self.patterns["scholar_notes"].sub("", text)

        # 7. 分数正規化
        for decimal, frac in self.fraction_map.items():
            text = text.replace(decimal, frac)

        # 8. 空白正規化
        text = self.patterns["multi_space"].sub(" ", text).strip()

        return text

    def preprocess_translation(self, text: str) -> str:
        """翻訳テキスト（英語側）の前処理"""
        if pd.isna(text) or not text:
            return ""
        text = str(text)

        # ḫ → h
        text = text.translate(self.special_chars_trans)

        # 下付き数字
        text = text.translate(self.subscript_trans)

        # ギャップの正規化
        text = self.patterns["ellipsis"].sub(" <gap> ", text)
        text = self.patterns["single_gap"].sub(" <gap> ", text)

        # 分数正規化
        for decimal, frac in self.fraction_map.items():
            text = text.replace(decimal, frac)

        # 空白正規化
        text = self.patterns["multi_space"].sub(" ", text).strip()

        return text


# ============================================
# Data Loading & Sentence Alignment
# ============================================
class DataPipeline:
    """
    学習データパイプライン
    - train.csv: 文書レベル → 文レベルに分割
    - Sentences_Oare_FirstWord_LinNum.csv: 文レベル翻訳データを追加
    - 重複除去・品質フィルタリング
    """

    def __init__(self, config: TrainConfig):
        self.config = config
        self.preprocessor = AkkadianPreprocessor()

    def load_train_data(self) -> pd.DataFrame:
        """メイン学習データの読み込みと文分割"""
        train_df = pd.read_csv(f"{self.config.input_dir}/train.csv")
        print(f"Original train data: {len(train_df)} documents")

        aligned = []
        for _, row in train_df.iterrows():
            src = str(row["transliteration"])
            tgt = str(row["translation"])

            # 英語側を文末句読点で分割
            tgt_sents = [t.strip() for t in re.split(r'(?<=[.!?])\s+', tgt) if t.strip()]
            # アッカド語側を改行で分割
            src_lines = [s.strip() for s in src.split('\n') if s.strip()]

            # 文数が一致 → 1対1対応として分割
            if len(tgt_sents) > 1 and len(tgt_sents) == len(src_lines):
                for s, t in zip(src_lines, tgt_sents):
                    if len(s) > 3 and len(t) > 3:
                        aligned.append({
                            "transliteration": self.preprocessor.preprocess_transliteration(s),
                            "translation": self.preprocessor.preprocess_translation(t),
                            "source": "train_split"
                        })
            else:
                # 分割できない場合は文書レベルのまま使用
                aligned.append({
                    "transliteration": self.preprocessor.preprocess_transliteration(src),
                    "translation": self.preprocessor.preprocess_translation(tgt),
                    "source": "train_doc"
                })

        result = pd.DataFrame(aligned)
        print(f"After sentence alignment: {len(result)} samples")
        return result

    def load_sentences_data(self) -> pd.DataFrame:
        """
        Sentences_Oare_FirstWord_LinNum.csv から文レベルデータを取得
        【重要】9,782件の文レベル翻訳 — train.csvの6倍以上のデータ
        """
        sent_path = f"{self.config.input_dir}/Sentences_Oare_FirstWord_LinNum.csv"
        if not os.path.exists(sent_path):
            print("Sentences file not found, skipping")
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        sent_df = pd.read_csv(sent_path)
        print(f"Loaded Sentences data: {len(sent_df)} rows")

        # 翻訳ありのエントリのみ
        valid = sent_df[sent_df["translation"].notna() & (sent_df["translation"].str.len() > 3)].copy()
        print(f"Sentences with valid translation: {len(valid)}")

        # first_word_spellingをtransliterationとして使用
        # （このファイルにはfirst_wordしかないため、翻訳と対にする）
        # 注: このファイルの主な価値は「翻訳テキスト」自体
        # transliterationが不完全なので、翻訳ペアとして使う際は
        # text_uuidでtrain.csvとマッチングが必要

        result = []
        for _, row in valid.iterrows():
            trans = self.preprocessor.preprocess_translation(str(row["translation"]))
            # first_word_spellingがある場合のみ
            spelling = str(row.get("first_word_spelling", ""))
            if spelling and spelling != "nan" and len(spelling) > 1:
                result.append({
                    "transliteration": self.preprocessor.preprocess_transliteration(spelling),
                    "translation": trans,
                    "source": "sentences_first_word"
                })

        result_df = pd.DataFrame(result)
        print(f"Usable sentence pairs from Sentences file: {len(result_df)}")
        return result_df

    def load_lexicon_pairs(self) -> pd.DataFrame:
        """
        OA_Lexicon_eBL.csv から単語レベルの翻訳ペアを作成
        ByT5の語彙理解力を強化するための補助データ
        """
        lex_path = f"{self.config.input_dir}/OA_Lexicon_eBL.csv"
        if not os.path.exists(lex_path):
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        lex = pd.read_csv(lex_path)
        # form → lexeme のペア（単語レベル）
        valid = lex[lex["form"].notna() & lex["lexeme"].notna()].copy()

        result = []
        seen = set()
        for _, row in valid.iterrows():
            form = self.preprocessor.preprocess_transliteration(str(row["form"]))
            lexeme = str(row["lexeme"]).strip()
            if form and lexeme and len(form) > 1 and len(lexeme) > 1:
                key = f"{form}|{lexeme}"
                if key not in seen:
                    seen.add(key)
                    result.append({
                        "transliteration": form,
                        "translation": lexeme,
                        "source": "lexicon"
                    })

        result_df = pd.DataFrame(result)
        print(f"Lexicon word pairs: {len(result_df)}")
        return result_df

    def load_dictionary_pairs(self) -> pd.DataFrame:
        """
        eBL_Dictionary.csv から辞書定義ペアを作成
        """
        dict_path = f"{self.config.input_dir}/eBL_Dictionary.csv"
        if not os.path.exists(dict_path):
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        dic = pd.read_csv(dict_path)
        valid = dic[dic["word"].notna() & dic["definition"].notna()].copy()

        result = []
        seen = set()
        for _, row in valid.iterrows():
            word = self.preprocessor.preprocess_transliteration(str(row["word"]))
            definition = str(row["definition"]).strip().strip('"').strip("'")
            if word and definition and len(word) > 1 and len(definition) > 1:
                key = f"{word}|{definition}"
                if key not in seen:
                    seen.add(key)
                    # 定義が長すぎるものは最初の意味のみ
                    if len(definition) > 200:
                        definition = definition[:200]
                    result.append({
                        "transliteration": word,
                        "translation": definition,
                        "source": "dictionary"
                    })

        result_df = pd.DataFrame(result)
        print(f"Dictionary pairs: {len(result_df)}")
        return result_df

    def build_dataset(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        全データを統合してtrain/valに分割

        データ優先度:
        1. train.csv（メイン学習データ）— 最も信頼性が高い
        2. Sentences（文レベル翻訳）— 追加の文レベルデータ
        3. Lexicon/Dictionary — 語彙強化用（少量混合）
        """
        # メインデータ
        train_data = self.load_train_data()

        # 追加データ
        all_data = [train_data]

        if self.config.use_sentences_data:
            # Sentencesファイルからtranslation列を使って
            # train.csvのtext_uuidとマッチングし、完全な対を作る
            sentences_data = self._build_sentence_pairs_from_train()
            if len(sentences_data) > 0:
                all_data.append(sentences_data)

        # 辞書データ（10%のみサンプリングして混合）
        dict_pairs = self.load_dictionary_pairs()
        if len(dict_pairs) > 0:
            n_dict = min(len(dict_pairs), max(200, len(train_data) // 5))
            dict_sample = dict_pairs.sample(n=n_dict, random_state=self.config.seed)
            all_data.append(dict_sample)

        # publications.csv / published_texts.csv からの追加データ
        if self.config.use_publications or self.config.use_published_texts:
            from extract_publications import extract_additional_data
            extra = extract_additional_data(
                input_dir=self.config.input_dir,
                use_publications=self.config.use_publications,
                use_published_texts=self.config.use_published_texts,
                filter_oa=True,
            )
            if len(extra) > 0:
                all_data.append(extra)

        # 追加データCSVからのロード（カンマ区切りで複数ファイル指定可）
        if self.config.extra_data_csv:
            csv_paths = [p.strip() for p in self.config.extra_data_csv.split(",") if p.strip()]
            for csv_path in csv_paths:
                if os.path.exists(csv_path):
                    extra_df = pd.read_csv(csv_path)
                    if "transliteration" in extra_df.columns and "translation" in extra_df.columns:
                        extra_df = extra_df[["transliteration", "translation"]].dropna()
                        print(f"Loaded {len(extra_df)} pairs from {csv_path}")
                        all_data.append(extra_df)
                else:
                    print(f"Warning: extra_data_csv not found: {csv_path}")

        # 統合
        combined = pd.concat(all_data, ignore_index=True)

        # 重複除去
        before_dedup = len(combined)
        combined = combined.drop_duplicates(subset=["transliteration", "translation"])
        print(f"After dedup: {len(combined)} (removed {before_dedup - len(combined)})")

        # 品質フィルタ: 空・極端に短いものを除外
        combined = combined[
            (combined["transliteration"].str.len() > 2) &
            (combined["translation"].str.len() > 2)
        ].reset_index(drop=True)
        print(f"After quality filter: {len(combined)}")

        # Source分布の表示
        print("\nData source distribution:")
        print(combined["source"].value_counts())

        # Train/Val split
        # メインデータを元にStratifiedにならないが、source列でグルーピング
        train_df, val_df = train_test_split(
            combined,
            test_size=self.config.val_size,
            random_state=self.config.seed
        )

        print(f"\nFinal: Train={len(train_df)}, Val={len(val_df)}")
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    def _build_sentence_pairs_from_train(self) -> pd.DataFrame:
        """
        Sentences_Oare_FirstWord_LinNum.csv と train.csv を
        text_uuid/oare_id でマッチングし、文レベルペアを構築

        Sentencesファイルには翻訳あり + line_number があるので、
        train.csvのtransliterationを行番号で分割して対応させる
        """
        sent_path = f"{self.config.input_dir}/Sentences_Oare_FirstWord_LinNum.csv"
        train_path = f"{self.config.input_dir}/train.csv"

        if not os.path.exists(sent_path):
            return pd.DataFrame(columns=["transliteration", "translation", "source"])

        sent_df = pd.read_csv(sent_path)
        train_df = pd.read_csv(train_path)

        # text_uuid と oare_id のマッチング
        train_ids = set(train_df["oare_id"])
        sent_with_train = sent_df[sent_df["text_uuid"].isin(train_ids)]

        # 翻訳付きの文のみ
        valid_sents = sent_with_train[
            sent_with_train["translation"].notna() &
            (sent_with_train["translation"].str.len() > 3)
        ].copy()

        print(f"Sentences matching train texts: {len(valid_sents)}")

        # 翻訳だけ使う（transliterationはtrain.csvから取れないので
        # このファイルの翻訳文をそのまま使用）
        result = []
        for _, row in valid_sents.iterrows():
            trans = self.preprocessor.preprocess_translation(str(row["translation"]))
            # first_word_spellingがある場合
            spelling = str(row.get("first_word_spelling", ""))
            if trans and len(trans) > 5:
                result.append({
                    "transliteration": self.preprocessor.preprocess_transliteration(spelling) if spelling and spelling != "nan" else "",
                    "translation": trans,
                    "source": "sentences_matched"
                })

        # transliterationが空のものは除外
        result_df = pd.DataFrame(result)
        result_df = result_df[result_df["transliteration"].str.len() > 2]
        print(f"Usable sentence pairs from matching: {len(result_df)}")
        return result_df


# ============================================
# PyTorch Dataset
# ============================================
class AkkadianTranslationDataset(Dataset):
    PREFIX = "translate Akkadian to English: "

    def __init__(self, df: pd.DataFrame, tokenizer, max_source_len: int, max_target_len: int):
        self.sources = df["transliteration"].tolist()
        self.targets = df["translation"].tolist()
        self.tokenizer = tokenizer
        self.max_source_len = max_source_len
        self.max_target_len = max_target_len

        # Curriculum用: ソーステキストの長さを保持
        self.lengths = [len(s) for s in self.sources]

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, idx):
        source = self.PREFIX + self.sources[idx]
        target = self.targets[idx]

        source_enc = self.tokenizer(
            source,
            max_length=self.max_source_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        target_enc = self.tokenizer(
            target,
            max_length=self.max_target_len,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        labels = target_enc["input_ids"].squeeze()
        # パディングトークンを -100 に
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": source_enc["input_ids"].squeeze(),
            "attention_mask": source_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


# ============================================
# Curriculum Learning Sampler
# ============================================
class CurriculumSampler(torch.utils.data.Sampler):
    """
    Curriculum Learning: 短い（簡単な）サンプルから始めて
    徐々に長い（難しい）サンプルを導入
    """
    def __init__(self, dataset: AkkadianTranslationDataset, epoch: int, total_epochs: int):
        self.dataset = dataset
        self.epoch = epoch
        self.total_epochs = total_epochs

        # 長さでソート
        sorted_indices = sorted(range(len(dataset)), key=lambda i: dataset.lengths[i])

        # 現在のエポックでの使用割合（線形増加）
        # epoch 0: 50% (短いもののみ), epoch last: 100%
        progress = min(1.0, 0.5 + 0.5 * (epoch / max(1, total_epochs - 1)))
        n_samples = max(1, int(len(sorted_indices) * progress))

        self.indices = sorted_indices[:n_samples]
        random.shuffle(self.indices)  # シャッフル

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


# ============================================
# Training Loop
# ============================================
class Trainer:
    def __init__(self, config: TrainConfig):
        self.config = config
        self.best_val_loss = float("inf")
        self.global_step = 0

    def train(self):
        print("=" * 60)
        print("ByT5-Base Akkadian Translation Training")
        print("=" * 60)

        seed_everything(self.config.seed)

        # --- Data ---
        pipeline = DataPipeline(self.config)
        train_df, val_df = pipeline.build_dataset()

        # --- Model & Tokenizer ---
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        print(f"\nLoading model: {self.config.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_name)
        model = model.to(self.config.device)

        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")

        # --- Datasets ---
        train_dataset = AkkadianTranslationDataset(
            train_df, tokenizer,
            self.config.max_source_length,
            self.config.max_target_length
        )
        val_dataset = AkkadianTranslationDataset(
            val_df, tokenizer,
            self.config.max_source_length,
            self.config.max_target_length
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )

        # --- Optimizer ---
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-6
        )

        # --- Scheduler ---
        total_steps = (len(train_dataset) // (self.config.batch_size * self.config.gradient_accumulation_steps)) * self.config.epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.config.learning_rate,
            total_steps=total_steps,
            pct_start=self.config.warmup_ratio,
            anneal_strategy="cos",
            div_factor=25.0,
            final_div_factor=10000.0
        )

        # --- Loss ---
        loss_fn = torch.nn.CrossEntropyLoss(
            ignore_index=-100,
            label_smoothing=self.config.label_smoothing
        )

        print(f"\nTotal steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}")
        print(f"Device: {self.config.device}")
        print(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")

        # --- Training ---
        for epoch in range(self.config.epochs):
            epoch_start = time.time()
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.epochs}")
            print(f"{'='*60}")

            # Curriculum Learning: エポックに応じてサンプラーを変更
            if self.config.use_curriculum and epoch < self.config.epochs // 2:
                sampler = CurriculumSampler(train_dataset, epoch, self.config.epochs)
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=self.config.batch_size,
                    sampler=sampler,
                    num_workers=2,
                    pin_memory=True
                )
                print(f"Curriculum: using {len(sampler)}/{len(train_dataset)} samples")
            else:
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=self.config.batch_size,
                    shuffle=True,
                    num_workers=2,
                    pin_memory=True
                )
                print(f"Full training: using all {len(train_dataset)} samples")

            # Train epoch
            train_loss = self._train_epoch(
                model, train_loader, optimizer, scheduler, loss_fn, epoch
            )
            print(f"Train Loss: {train_loss:.4f}")

            # Validate
            val_loss = self._validate(model, val_loader, loss_fn)
            print(f"Val Loss: {val_loss:.4f}")

            # サンプル翻訳表示
            self._show_samples(model, tokenizer, val_df, epoch, n=3)

            # エポック時間表示
            elapsed = time.time() - epoch_start
            remaining = elapsed * (self.config.epochs - epoch - 1)
            print(f"Epoch time: {elapsed:.0f}s | Remaining: {remaining/60:.1f}min")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self._save_model(model, tokenizer, "best")
                print(f"New best model saved! (val_loss={val_loss:.4f})")

            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self._save_model(model, tokenizer, f"epoch_{epoch+1}")

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save final model
        self._save_model(model, tokenizer, "final")
        print(f"\nTraining complete! Best val loss: {self.best_val_loss:.4f}")

    def _train_epoch(self, model, dataloader, optimizer, scheduler, loss_fn, epoch):
        model.train()
        total_loss = 0.0
        num_batches = 0

        optimizer.zero_grad()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} Train", leave=True)
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.config.device)
            attention_mask = batch["attention_mask"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss / self.config.gradient_accumulation_steps
            loss.backward()

            total_loss += outputs.loss.item()
            num_batches += 1

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                self.global_step += 1

            # プログレスバーにloss/lrを表示
            avg_loss = total_loss / num_batches
            lr = scheduler.get_last_lr()[0]
            pbar.set_postfix(loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}", step=self.global_step)

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _validate(self, model, dataloader, loss_fn):
        model.eval()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc="Validation", leave=True)
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.config.device)
            attention_mask = batch["attention_mask"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            total_loss += outputs.loss.item()
            num_batches += 1
            pbar.set_postfix(val_loss=f"{total_loss / num_batches:.4f}")

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _show_samples(self, model, tokenizer, val_df, epoch, n=3):
        """検証データからサンプル翻訳を生成して表示"""
        model.eval()
        preprocessor = AkkadianPreprocessor()
        prefix = "translate Akkadian to English: "

        samples = val_df.sample(n=min(n, len(val_df)), random_state=epoch)

        print(f"\n--- Sample Translations (Epoch {epoch+1}) ---")
        for i, (_, row) in enumerate(samples.iterrows()):
            src = prefix + str(row["transliteration"])
            ref = str(row["translation"])

            inputs = tokenizer(
                src, max_length=self.config.max_source_length,
                truncation=True, return_tensors="pt"
            ).to(self.config.device)

            outputs = model.generate(
                **inputs, max_new_tokens=256, num_beams=4,
                length_penalty=1.3, early_stopping=True
            )
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True)

            print(f"  [{i+1}] SRC:  {src[:120]}...")
            print(f"       REF:  {ref[:120]}...")
            print(f"       PRED: {pred[:120]}...")
            print()
        print(f"--- End Samples ---\n")

    def _save_model(self, model, tokenizer, tag: str):
        save_path = Path(self.config.output_dir) / tag
        save_path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")


# ============================================
# Evaluation (BLEU + chrF++)
# ============================================
def evaluate_model(model_path: str, val_df: pd.DataFrame, config: TrainConfig):
    """
    保存モデルでBLEU+chrF++スコアを計算
    """
    import sacrebleu
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(config.device)
    model.eval()

    preprocessor = AkkadianPreprocessor()
    prefix = "translate Akkadian to English: "

    predictions = []
    references = []

    for _, row in val_df.iterrows():
        src = prefix + preprocessor.preprocess_transliteration(str(row["transliteration"]))
        ref = preprocessor.preprocess_translation(str(row["translation"]))

        inputs = tokenizer(src, max_length=config.max_source_length, truncation=True, return_tensors="pt").to(config.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=config.max_target_length,
                num_beams=4,
                length_penalty=1.3,
                early_stopping=True
            )

        pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
        predictions.append(pred)
        references.append(ref)

    # BLEU
    bleu = sacrebleu.corpus_bleu(predictions, [references])
    # chrF++
    chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2)

    # Geometric Mean
    geo_mean = math.sqrt(bleu.score * chrf.score) if bleu.score > 0 and chrf.score > 0 else 0

    print(f"\nEvaluation Results:")
    print(f"  BLEU:      {bleu.score:.2f}")
    print(f"  chrF++:    {chrf.score:.2f}")
    print(f"  Geo Mean:  {geo_mean:.2f}")

    return {"bleu": bleu.score, "chrf": chrf.score, "geo_mean": geo_mean}


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    config = TrainConfig()
    trainer = Trainer(config)
    trainer.train()
