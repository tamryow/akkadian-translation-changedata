"""
Script 3: 高度推論パイプライン
============================================
【狙い】
- 複数モデルのアンサンブル
- MBRデコーディング（Minimum Bayes Risk）
- 高度な後処理パイプライン
- バケットバッチングによる効率化

【コンペ実証済みの最適化】(Discussions分析より)
- length_penalty=1.3-1.5 → +0.1
- バケットバッチング → +0.1
- MBRデコーディング → +0.1-0.3
- 後処理の正規化 → +0.1-0.2

【使い方】
1. train_byt5_base.py or train_finetune_pretrained.py でモデルを学習
2. このスクリプトで推論 + 提出ファイル生成
3. 複数モデルのアンサンブルも可能

【Kaggle環境】
- GPU: T4 (推論は軽い)
- 実行時間目安: 1-3時間
"""

import os
import re
import gc
import math
import json
import random
import logging
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from contextlib import nullcontext

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# ============================================
# Configuration
# ============================================
@dataclass
class InferenceConfig:
    # --- Paths ---
    test_data_path: str = "/kaggle/input/deep-past-initiative-machine-translation/test.csv"
    output_dir: str = "/kaggle/working/"

    # --- Models (アンサンブル用: 複数指定可能) ---
    model_paths: List[str] = field(default_factory=lambda: [
        # メインモデル（事前学習済み）
        "/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr/pytorch/default/6",
        # ファインチューニング済みモデル (Script 2の出力)
        # "/kaggle/working/finetuned-akkadian/best",
        # ByT5-base学習モデル (Script 1の出力)
        # "/kaggle/working/byt5-base-akkadian/best",
    ])

    # --- Generation ---
    max_length: int = 512
    max_new_tokens: int = 512
    batch_size: int = 1         # 安全な値（MBR使用時は1推奨）
    num_workers: int = 2

    # Beam Search
    num_beams: int = 8
    length_penalty: float = 1.3  # 実証済み: 1.3-1.5が最適
    early_stopping: bool = True
    repetition_penalty: float = 1.2

    # --- MBR Decoding ---
    use_mbr: bool = True
    mbr_beam_candidates: int = 4    # ビームサーチから候補数
    mbr_sample_candidates: int = 3  # サンプリングから候補数
    mbr_top_p: float = 0.9
    mbr_temperature: float = 0.7

    # --- Ensemble ---
    ensemble_method: str = "mbr"  # "mbr" or "voting"

    # --- Optimizations ---
    use_bucket_batching: bool = True
    num_buckets: int = 4
    use_bf16: bool = True
    use_adaptive_beams: bool = True

    # --- Postprocessing ---
    aggressive_postprocessing: bool = True

    seed: int = 42

    def __post_init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        # BF16サポートチェック
        if self.use_bf16 and torch.cuda.is_available():
            self.use_bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        else:
            self.use_bf16 = False


# ============================================
# Preprocessing
# ============================================
class Preprocessor:
    def __init__(self):
        self.subscript_trans = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
        self.special_chars_trans = str.maketrans("ḫḪ", "hH")
        self.patterns = {
            "ellipsis": re.compile(r"(\.{3,}|…+|\[…\]|\[\.+\])"),
            "single_gap": re.compile(r"\[x\]"),
            "multi_x": re.compile(r"xx+"),
            "multi_space": re.compile(r"\s+"),
        }

    def __call__(self, text: str) -> str:
        if pd.isna(text) or not text:
            return ""
        text = str(text)
        text = text.translate(self.special_chars_trans)
        text = text.translate(self.subscript_trans)
        text = self.patterns["ellipsis"].sub(" <gap> ", text)
        text = self.patterns["single_gap"].sub(" <gap> ", text)
        text = self.patterns["multi_x"].sub(" <gap> ", text)
        text = self.patterns["multi_space"].sub(" ", text).strip()
        return text


# ============================================
# Postprocessing
# ============================================
class Postprocessor:
    """
    後処理パイプライン - コンペのスコアリングルールに完全準拠

    処理順序:
    1. 特殊文字正規化 (ḫ→h, 下付き数字)
    2. ギャップタグ統一
    3. 禁止文字削除
    4. 分数変換
    5. 重複語削除
    6. 句読点修正
    7. 空白正規化
    """

    def __init__(self, aggressive: bool = True):
        self.aggressive = aggressive

        # 文字変換テーブル
        self.subscript_trans = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
        self.special_chars_trans = str.maketrans("ḫḪ", "hH")

        # 禁止文字 (コンペ許可文字以外)
        self.forbidden_chars = '!()"——<>⌈⌋⌊[]+ʾ;'
        self.forbidden_trans = str.maketrans("", "", self.forbidden_chars)

        # パターン
        self.patterns = {
            "gap_norm": re.compile(r"(\[x\]|\(x\)|\bx\b)", re.I),
            "big_gap_norm": re.compile(r"(\.{3,}|…|\[\.+\])"),
            "annotations": re.compile(r"\((fem|plur|pl|sing|singular|plural|\?|!)\.\s*\w*\)", re.I),
            "repeated_words": re.compile(r"\b(\w+)(?:\s+\1\b)+"),
            "multi_space": re.compile(r"\s+"),
            "punct_space": re.compile(r"\s+([.,:])"),
            "repeated_punct": re.compile(r"([.,])\1+"),
        }

        # 分数マッピング
        self.fraction_patterns = [
            (re.compile(r"(\d+)\.5\b"), r"\1 ½"),
            (re.compile(r"\b0\.5\b"), "½"),
            (re.compile(r"(\d+)\.25\b"), r"\1 ¼"),
            (re.compile(r"\b0\.25\b"), "¼"),
            (re.compile(r"(\d+)\.75\b"), r"\1 ¾"),
            (re.compile(r"\b0\.75\b"), "¾"),
            (re.compile(r"(\d+)\.333+\b"), r"\1 ⅓"),
            (re.compile(r"\b0\.333+\b"), "⅓"),
            (re.compile(r"(\d+)\.666+\b"), r"\1 ⅔"),
            (re.compile(r"\b0\.666+\b"), "⅔"),
            (re.compile(r"(\d+)\.166+\b"), r"\1 ⅙"),
            (re.compile(r"\b0\.166+\b"), "⅙"),
            (re.compile(r"(\d+)\.833+\b"), r"\1 ⅚"),
            (re.compile(r"\b0\.833+\b"), "⅚"),
            (re.compile(r"\b0\.125\b"), "⅛"),
            (re.compile(r"\b0\.375\b"), "⅜"),
            (re.compile(r"\b0\.625\b"), "⅝"),
            (re.compile(r"\b0\.875\b"), "⅞"),
        ]

    def __call__(self, text: str) -> str:
        if not text or not isinstance(text, str):
            return ""

        text = text.strip()

        # 1. 特殊文字正規化
        text = text.translate(self.special_chars_trans)
        text = text.translate(self.subscript_trans)

        if self.aggressive:
            # 2. ギャップタグ統一
            text = self.patterns["gap_norm"].sub("<gap>", text)
            text = self.patterns["big_gap_norm"].sub("<gap>", text)
            # 隣接ギャップをマージ
            text = text.replace("<gap> <gap>", "<gap>")

            # 3. 学者注記削除
            text = self.patterns["annotations"].sub("", text)

            # 4. ギャップを保護してから禁止文字削除
            text = text.replace("<gap>", "\x00GAP\x00")
            text = text.translate(self.forbidden_trans)
            text = text.replace("\x00GAP\x00", " <gap> ")

            # 5. 分数変換 (スペース付き: "2 ½" が正式)
            for pattern, replacement in self.fraction_patterns:
                text = pattern.sub(replacement, text)

            # 6. 重複語削除
            text = self.patterns["repeated_words"].sub(r"\1", text)

            # 7. N-gram重複削除 (4-gram → 2-gram)
            for n in range(4, 1, -1):
                pattern = r"\b((?:\w+\s+){" + str(n - 1) + r"}\w+)(?:\s+\1\b)+"
                text = re.sub(pattern, r"\1", text)

            # 8. 句読点修正
            text = self.patterns["punct_space"].sub(r"\1", text)
            text = self.patterns["repeated_punct"].sub(r"\1", text)

        # 9. 最終空白正規化
        text = self.patterns["multi_space"].sub(" ", text).strip()
        text = text.strip("-").strip()

        return text


# ============================================
# Dataset
# ============================================
class InferenceDataset(Dataset):
    PREFIX = "translate Akkadian to English: "

    def __init__(self, df: pd.DataFrame, preprocessor: Preprocessor):
        self.ids = df["id"].tolist()
        raw_texts = df["transliteration"].tolist()
        self.texts = [self.PREFIX + preprocessor(str(t)) for t in raw_texts]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return self.ids[idx], self.texts[idx]


# ============================================
# Bucket Batch Sampler
# ============================================
class BucketSampler(Sampler):
    def __init__(self, dataset: InferenceDataset, batch_size: int, num_buckets: int):
        lengths = [len(t.split()) for _, t in dataset]
        sorted_indices = sorted(range(len(lengths)), key=lambda i: lengths[i])

        bucket_size = max(1, len(sorted_indices) // num_buckets)
        self.batches = []

        for i in range(num_buckets):
            start = i * bucket_size
            end = None if i == num_buckets - 1 else (i + 1) * bucket_size
            bucket = sorted_indices[start:end]
            for j in range(0, len(bucket), batch_size):
                self.batches.append(bucket[j:j + batch_size])

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


# ============================================
# MBR Decoder
# ============================================
class MBRDecoder:
    """
    Minimum Bayes Risk (MBR) デコーディング

    【原理】
    複数の候補翻訳を生成し、「他の候補との平均類似度が最も高い」
    翻訳を選択する。ビームサーチの最尤推定よりも、
    コーパスレベルのBLEU/chrF++スコアと相関が高い。

    【実装】
    1. ビームサーチで top-K 候補を取得
    2. サンプリングで追加候補を取得
    3. 全候補間のchrF++スコアを計算
    4. 平均類似度最大の候補を選択
    """

    def __init__(self):
        import sacrebleu
        self.chrf = sacrebleu.metrics.CHRF(word_order=2)

    def similarity(self, a: str, b: str) -> float:
        a = (a or "").strip()
        b = (b or "").strip()
        if not a or not b:
            return 0.0
        return float(self.chrf.sentence_score(a, [b]).score)

    def select_best(self, candidates: List[str]) -> str:
        # 重複除去（順序保持）
        seen = set()
        unique = []
        for c in candidates:
            c = c.strip()
            if c and c not in seen:
                seen.add(c)
                unique.append(c)

        if not unique:
            return ""
        if len(unique) == 1:
            return unique[0]

        # 各候補の平均chrF++スコアを計算
        n = len(unique)
        best_idx, best_score = 0, -1e9

        for i in range(n):
            total = 0.0
            for j in range(n):
                if i != j:
                    total += self.similarity(unique[i], unique[j])
            avg = total / (n - 1)
            if avg > best_score:
                best_score = avg
                best_idx = i

        return unique[best_idx]


# ============================================
# Inference Engine
# ============================================
class InferenceEngine:
    def __init__(self, config: InferenceConfig):
        self.config = config
        self.preprocessor = Preprocessor()
        self.postprocessor = Postprocessor(aggressive=config.aggressive_postprocessing)
        self.mbr = MBRDecoder() if config.use_mbr else None

        # ロガー設定
        logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
        self.logger = logging.getLogger(__name__)

    def load_model(self, model_path: str):
        """モデルとトークナイザーの読み込み"""
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        self.logger.info(f"Loading model: {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        model = model.to(self.config.device).eval()

        # MatMul precision
        if self.config.device.type == "cuda":
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

        n_params = sum(p.numel() for p in model.parameters())
        self.logger.info(f"Loaded {n_params:,} parameters")

        return model, tokenizer

    def _get_autocast_ctx(self):
        if self.config.use_bf16 and self.config.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _collate(self, batch, tokenizer):
        ids = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        encoded = tokenizer(
            texts, max_length=self.config.max_length,
            padding=True, truncation=True, return_tensors="pt"
        )
        return ids, encoded

    def _generate_candidates(self, model, tokenizer, input_ids, attention_mask) -> List[List[str]]:
        """
        MBR用: 複数候補を生成
        ビームサーチ + サンプリングで候補プールを構築
        """
        batch_size = input_ids.shape[0]

        common_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "repetition_penalty": self.config.repetition_penalty,
            "use_cache": True,
        }

        # --- Beam candidates ---
        n_beam = self.config.mbr_beam_candidates
        beam_out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_beams=max(self.config.num_beams, n_beam),
            num_return_sequences=n_beam,
            length_penalty=self.config.length_penalty,
            early_stopping=self.config.early_stopping,
            do_sample=False,
            **common_kwargs,
        )
        beam_texts = tokenizer.batch_decode(beam_out, skip_special_tokens=True)

        # --- Sample candidates ---
        n_sample = self.config.mbr_sample_candidates
        if n_sample > 0:
            sample_out = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_beams=1,
                num_return_sequences=n_sample,
                do_sample=True,
                top_p=self.config.mbr_top_p,
                temperature=self.config.mbr_temperature,
                **common_kwargs,
            )
            sample_texts = tokenizer.batch_decode(sample_out, skip_special_tokens=True)
        else:
            sample_texts = []

        # バッチごとに候補をまとめる
        pools = []
        for i in range(batch_size):
            cands = beam_texts[i * n_beam:(i + 1) * n_beam]
            if sample_texts:
                cands += sample_texts[i * n_sample:(i + 1) * n_sample]
            pools.append(cands)

        return pools

    def run_single_model(self, model_path: str, test_df: pd.DataFrame) -> pd.DataFrame:
        """単一モデルでの推論"""
        model, tokenizer = self.load_model(model_path)

        dataset = InferenceDataset(test_df, self.preprocessor)

        # DataLoader
        if self.config.use_bucket_batching:
            sampler = BucketSampler(dataset, self.config.batch_size, self.config.num_buckets)
            loader = DataLoader(
                dataset, batch_sampler=sampler,
                num_workers=self.config.num_workers,
                collate_fn=lambda b: self._collate(b, tokenizer),
                pin_memory=True,
            )
        else:
            loader = DataLoader(
                dataset, batch_size=self.config.batch_size, shuffle=False,
                num_workers=self.config.num_workers,
                collate_fn=lambda b: self._collate(b, tokenizer),
                pin_memory=True,
            )

        results = []

        with torch.inference_mode():
            for batch_ids, encoded in tqdm(loader, desc="Translating"):
                input_ids = encoded.input_ids.to(self.config.device)
                attention_mask = encoded.attention_mask.to(self.config.device)

                with self._get_autocast_ctx():
                    if self.config.use_mbr and self.mbr:
                        # MBRデコーディング
                        candidate_pools = self._generate_candidates(
                            model, tokenizer, input_ids, attention_mask
                        )
                        translations = [self.mbr.select_best(pool) for pool in candidate_pools]
                    else:
                        # 標準ビームサーチ
                        outputs = model.generate(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            num_beams=self.config.num_beams,
                            max_new_tokens=self.config.max_new_tokens,
                            length_penalty=self.config.length_penalty,
                            early_stopping=self.config.early_stopping,
                            repetition_penalty=self.config.repetition_penalty,
                            use_cache=True,
                        )
                        translations = tokenizer.batch_decode(outputs, skip_special_tokens=True)

                # 後処理
                translations = [self.postprocessor(t) for t in translations]

                for bid, trans in zip(batch_ids, translations):
                    results.append({"id": bid, "translation": trans})

                # 定期的なキャッシュクリア
                if torch.cuda.is_available() and len(results) % 100 == 0:
                    torch.cuda.empty_cache()

        # メモリ解放
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return pd.DataFrame(results)

    def run_ensemble(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        複数モデルのアンサンブル推論

        方法: 各モデルの予測をMBRで統合
        - 全モデルの翻訳候補をプールに集約
        - chrF++ベースのMBRで最適候補を選択
        """
        all_predictions = {}  # id -> [候補リスト]

        for model_path in self.config.model_paths:
            self.logger.info(f"\n{'='*40}")
            self.logger.info(f"Running model: {model_path}")
            self.logger.info(f"{'='*40}")

            result_df = self.run_single_model(model_path, test_df)

            for _, row in result_df.iterrows():
                rid = row["id"]
                if rid not in all_predictions:
                    all_predictions[rid] = []
                all_predictions[rid].append(row["translation"])

        # MBRでアンサンブル統合
        if len(self.config.model_paths) > 1 and self.mbr:
            self.logger.info("\nEnsembling with MBR...")
            final_results = []
            for rid in sorted(all_predictions.keys()):
                candidates = all_predictions[rid]
                best = self.mbr.select_best(candidates)
                final_results.append({"id": rid, "translation": best})
        else:
            # 単一モデルの場合はそのまま
            final_results = [{"id": k, "translation": v[0]} for k, v in sorted(all_predictions.items())]

        return pd.DataFrame(final_results)

    def run(self):
        """メイン実行"""
        self.logger.info("=" * 60)
        self.logger.info("Advanced Inference Pipeline")
        self.logger.info("=" * 60)
        self.logger.info(f"Device: {self.config.device}")
        self.logger.info(f"BF16: {self.config.use_bf16}")
        self.logger.info(f"MBR: {self.config.use_mbr}")
        self.logger.info(f"Models: {len(self.config.model_paths)}")
        self.logger.info(f"Bucket batching: {self.config.use_bucket_batching}")

        # テストデータ読み込み
        test_df = pd.read_csv(self.config.test_data_path)
        self.logger.info(f"Test samples: {len(test_df)}")

        # 推論実行
        if len(self.config.model_paths) > 1:
            results_df = self.run_ensemble(test_df)
        else:
            results_df = self.run_single_model(self.config.model_paths[0], test_df)

        # 提出ファイル保存
        submission = results_df.sort_values("id").reset_index(drop=True)

        # 最終バリデーション
        self._validate(submission)

        # 保存
        output_path = Path(self.config.output_dir) / "submission.csv"
        submission.to_csv(output_path, index=False)
        self.logger.info(f"\nSubmission saved: {output_path}")
        self.logger.info(f"Total: {len(submission)} translations")

        return submission

    def _validate(self, df: pd.DataFrame):
        """提出ファイルのバリデーション"""
        print("\n" + "=" * 50)
        print("Validation Report")
        print("=" * 50)

        # 空チェック
        empty = df["translation"].astype(str).str.strip().eq("").sum()
        print(f"Empty translations: {empty} ({100*empty/len(df):.1f}%)")

        # 長さ統計
        lengths = df["translation"].astype(str).str.len()
        print(f"Length - Mean: {lengths.mean():.0f}, Min: {lengths.min()}, Max: {lengths.max()}")

        # 禁止文字チェック
        forbidden = '!()"——<>⌈⌋⌊[]+ʾ;'
        n_forbidden = 0
        for _, row in df.iterrows():
            if any(c in str(row["translation"]) for c in forbidden):
                n_forbidden += 1
        print(f"Translations with forbidden chars: {n_forbidden}")

        # サンプル表示
        print("\nSamples:")
        for _, row in df.head(3).iterrows():
            text = str(row["translation"])[:100]
            print(f"  ID {row['id']}: {text}...")

        print("=" * 50)


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    config = InferenceConfig()
    engine = InferenceEngine(config)
    submission = engine.run()
