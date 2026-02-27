"""
Script 2: 事前学習済みAkkadianモデルのファインチューニング
============================================
【狙い】
- HuggingFaceで公開されている事前学習済みAkkadianモデルをベースに
  さらにファインチューニングを行う
- 既にAkkadian→English翻訳を学習済みのモデルに対して、
  コンペ固有のデータ・前処理で追加学習し、スコアを底上げ

【使用モデル候補】
1. mattiaangeli/byt5-akkadian-mbr （LB 35.4のモデル）
2. assiabenkedia/byt5-akkadian-optimized-34x （LB 34.9-35.1）
→ Kaggle Modelsとして利用可能

【戦略】
- 小さいLR（1e-5〜5e-5）で慎重にファインチューニング
- train.csv + Sentences データで追加学習
- 過学習防止のためEarly Stopping
- HuggingFace Trainerを使用（安定性・評価の容易さ）

【期待スコア】
- ベース35.4 → 36-37程度を目標
- 上位層(36.5+)に食い込む可能性

【Kaggle環境想定】
- GPU: T4 (16GB VRAM)
- 実行時間: 9時間以内
- インターネット無効（事前にモデルをKaggle Datasetsに登録）
"""

import os
import gc
import re
import math
import time
import random
import warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")


# ============================================
# Configuration
# ============================================
@dataclass
class FinetuneConfig:
    # --- Model ---
    # Kaggle Modelsに登録した事前学習済みモデルのパス
    # 方法1: mattiaangeli/byt5-akkadian-mbr をKaggle Modelsとして使用
    # 方法2: assiabenkedia/byt5-akkadian-optimized-34x を使用
    model_path: str = "/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr/pytorch/default/6"

    # 代替: HuggingFaceから直接（オフライン対応）
    # model_path: str = "/kaggle/input/byt5-akkadian-optimized-34x"

    max_source_length: int = 512
    max_target_length: int = 512

    # --- Training ---
    # ★ 事前学習済みモデルには小さいLR
    epochs: int = 5                  # 少ないエポック（過学習防止）
    batch_size: int = 4
    gradient_accumulation_steps: int = 2  # effective batch = 8
    learning_rate: float = 2e-5      # ★ 小さいLR (ファインチューニング用)
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    label_smoothing: float = 0.05    # 小さめ（既に学習済みなので）

    # --- Early Stopping ---
    patience: int = 3
    min_delta: float = 0.001

    # --- Data ---
    input_dir: str = "/kaggle/input/deep-past-initiative-machine-translation"
    output_dir: str = "/kaggle/working/finetuned-akkadian"
    val_size: float = 0.05

    # --- Data Augmentation ---
    use_back_translation_noise: bool = True  # 入力ノイズ付加
    noise_prob: float = 0.1                  # 10%の確率で文字を変換

    # --- Additional Data ---
    use_publications: bool = False   # publications.csv から追加抽出 (メモリ64GB+推奨)
    use_published_texts: bool = False  # published_texts.csv から追加抽出
    extra_data_csv: str = ""         # LLM抽出済みCSVのパス（空=使用しない）

    # --- R-Drop Regularization ---
    use_rdrop: bool = True
    rdrop_alpha: float = 0.5

    seed: int = 42
    log_steps: int = 25
    eval_epochs: int = 1  # 毎エポック評価

    def __post_init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)


# ============================================
# Preprocessing (Script 1と同じ + 追加機能)
# ============================================
class AkkadianPreprocessor:
    def __init__(self):
        self.subscript_trans = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
        self.special_chars_trans = str.maketrans("ḫḪ", "hH")
        self.patterns = {
            "ellipsis": re.compile(r"(\.{3,}|…+|……|\[…\]|\[\.+\])"),
            "single_gap": re.compile(r"\[x\]"),
            "multi_x": re.compile(r"xx+"),
            "paren_det": re.compile(r"\(([a-z0-9]+)\)(?=[A-Z])"),
            "scholar_notes": re.compile(r"[!?/]"),
            "angle_brackets": re.compile(r"<([^>]+)>"),
            "multi_space": re.compile(r"\s+"),
        }
        self.fraction_map = {
            "0.5": "½", "0.25": "¼", "0.75": "¾",
            "0.33333": "⅓", "0.3333": "⅓", "0.333": "⅓",
            "0.66667": "⅔", "0.6667": "⅔", "0.667": "⅔",
            "0.16667": "⅙", "0.1667": "⅙",
            "0.83333": "⅚", "0.8333": "⅚",
            "0.125": "⅛", "0.375": "⅜", "0.625": "⅝", "0.875": "⅞",
        }

    def preprocess_transliteration(self, text: str) -> str:
        if pd.isna(text) or not text:
            return ""
        text = str(text)
        text = text.translate(self.special_chars_trans)
        text = text.translate(self.subscript_trans)
        text = self.patterns["paren_det"].sub(r"{\1}", text)
        text = self.patterns["ellipsis"].sub(" <gap> ", text)
        text = self.patterns["single_gap"].sub(" <gap> ", text)
        text = self.patterns["multi_x"].sub(" <gap> ", text)
        text = self.patterns["angle_brackets"].sub(r"\1", text)
        text = self.patterns["scholar_notes"].sub("", text)
        for decimal, frac in self.fraction_map.items():
            text = text.replace(decimal, frac)
        text = self.patterns["multi_space"].sub(" ", text).strip()
        return text

    def preprocess_translation(self, text: str) -> str:
        if pd.isna(text) or not text:
            return ""
        text = str(text)
        text = text.translate(self.special_chars_trans)
        text = text.translate(self.subscript_trans)
        text = self.patterns["ellipsis"].sub(" <gap> ", text)
        text = self.patterns["single_gap"].sub(" <gap> ", text)
        for decimal, frac in self.fraction_map.items():
            text = text.replace(decimal, frac)
        text = self.patterns["multi_space"].sub(" ", text).strip()
        return text


# ============================================
# Data Augmentation: Input Noise
# ============================================
class InputNoiseAugmenter:
    """
    入力テキストにノイズを付加してロバスト性を高める
    アッカド語の翻字はOCR由来のノイズが多いため、
    学習時にもノイズ耐性をつける

    ノイズの種類:
    1. ハイフン削除/追加
    2. 文字スワップ
    3. ランダム文字ドロップ
    """

    def __init__(self, prob: float = 0.1, seed: int = 42):
        self.prob = prob
        self.rng = random.Random(seed)

    def augment(self, text: str) -> str:
        if self.rng.random() > 0.5:  # 50%の確率でノイズなし
            return text

        tokens = text.split()
        result = []
        for token in tokens:
            if self.rng.random() < self.prob:
                # ノイズタイプをランダム選択
                noise_type = self.rng.choice(["swap", "drop", "hyphen"])
                if noise_type == "swap" and len(token) > 2:
                    # 隣接文字スワップ
                    chars = list(token)
                    idx = self.rng.randint(0, len(chars) - 2)
                    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
                    token = "".join(chars)
                elif noise_type == "drop" and len(token) > 3:
                    # 1文字ドロップ
                    idx = self.rng.randint(0, len(token) - 1)
                    token = token[:idx] + token[idx + 1:]
                elif noise_type == "hyphen":
                    # ハイフン操作
                    if "-" in token and self.rng.random() < 0.3:
                        token = token.replace("-", "", 1)
            result.append(token)

        return " ".join(result)


# ============================================
# Data Pipeline
# ============================================
def build_training_data(config: FinetuneConfig):
    """
    学習データの構築
    - train.csv のメインデータ
    - Sentences_Oare_FirstWord_LinNum.csv の追加データ
    """
    preprocessor = AkkadianPreprocessor()

    # --- Main training data ---
    train_df = pd.read_csv(f"{config.input_dir}/train.csv")
    print(f"Original train: {len(train_df)} docs")

    # 文レベル分割
    aligned = []
    for _, row in train_df.iterrows():
        src = str(row["transliteration"])
        tgt = str(row["translation"])

        tgt_sents = [t.strip() for t in re.split(r'(?<=[.!?])\s+', tgt) if t.strip()]
        src_lines = [s.strip() for s in src.split('\n') if s.strip()]

        if len(tgt_sents) > 1 and len(tgt_sents) == len(src_lines):
            for s, t in zip(src_lines, tgt_sents):
                if len(s) > 3 and len(t) > 3:
                    aligned.append({
                        "transliteration": preprocessor.preprocess_transliteration(s),
                        "translation": preprocessor.preprocess_translation(t)
                    })
        else:
            aligned.append({
                "transliteration": preprocessor.preprocess_transliteration(src),
                "translation": preprocessor.preprocess_translation(tgt)
            })

    main_df = pd.DataFrame(aligned)
    print(f"After alignment: {len(main_df)} samples")

    # --- Sentences data (追加翻訳データ) ---
    sent_path = f"{config.input_dir}/Sentences_Oare_FirstWord_LinNum.csv"
    if os.path.exists(sent_path):
        sent_df = pd.read_csv(sent_path)
        valid_sents = sent_df[
            sent_df["translation"].notna() &
            (sent_df["translation"].str.len() > 5) &
            sent_df["first_word_spelling"].notna() &
            (sent_df["first_word_spelling"].str.len() > 1)
        ].copy()

        sent_pairs = []
        for _, row in valid_sents.iterrows():
            sent_pairs.append({
                "transliteration": preprocessor.preprocess_transliteration(str(row["first_word_spelling"])),
                "translation": preprocessor.preprocess_translation(str(row["translation"]))
            })
        sent_pairs_df = pd.DataFrame(sent_pairs)
        sent_pairs_df = sent_pairs_df[sent_pairs_df["transliteration"].str.len() > 2]
        print(f"Sentences pairs: {len(sent_pairs_df)}")

        combined = pd.concat([main_df, sent_pairs_df], ignore_index=True)
    else:
        combined = main_df

    # publications.csv / published_texts.csv からの追加データ
    if config.use_publications or config.use_published_texts:
        from extract_publications import extract_additional_data
        extra = extract_additional_data(
            input_dir=config.input_dir,
            use_publications=config.use_publications,
            use_published_texts=config.use_published_texts,
            filter_oa=True,
        )
        if len(extra) > 0:
            combined = pd.concat([combined, extra[["transliteration", "translation"]]], ignore_index=True)

    # 追加データCSVからのロード（カンマ区切りで複数ファイル指定可）
    if config.extra_data_csv:
        csv_paths = [p.strip() for p in config.extra_data_csv.split(",") if p.strip()]
        for csv_path in csv_paths:
            if os.path.exists(csv_path):
                extra_df = pd.read_csv(csv_path)
                if "transliteration" in extra_df.columns and "translation" in extra_df.columns:
                    extra_df = extra_df[["transliteration", "translation"]].dropna()
                    print(f"Loaded {len(extra_df)} pairs from {csv_path}")
                    combined = pd.concat([combined, extra_df], ignore_index=True)
            else:
                print(f"Warning: extra_data_csv not found: {csv_path}")

    # 重複除去
    combined = combined.drop_duplicates(subset=["transliteration", "translation"])
    combined = combined[
        (combined["transliteration"].str.len() > 2) &
        (combined["translation"].str.len() > 2)
    ].reset_index(drop=True)

    print(f"Total training data: {len(combined)}")

    # Train/Val split
    train_split, val_split = train_test_split(
        combined, test_size=config.val_size, random_state=config.seed
    )
    print(f"Train: {len(train_split)}, Val: {len(val_split)}")

    return train_split.reset_index(drop=True), val_split.reset_index(drop=True)


# ============================================
# Dataset
# ============================================
class AkkadianDataset(torch.utils.data.Dataset):
    PREFIX = "translate Akkadian to English: "

    def __init__(self, df, tokenizer, config: FinetuneConfig, augmenter=None, is_train=True):
        self.sources = df["transliteration"].tolist()
        self.targets = df["translation"].tolist()
        self.tokenizer = tokenizer
        self.config = config
        self.augmenter = augmenter if is_train else None
        self.is_train = is_train

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, idx):
        source = self.sources[idx]
        target = self.targets[idx]

        # 学習時のみノイズ付加
        if self.augmenter and self.is_train:
            source = self.augmenter.augment(source)

        source = self.PREFIX + source

        source_enc = self.tokenizer(
            source,
            max_length=self.config.max_source_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        target_enc = self.tokenizer(
            target,
            max_length=self.config.max_target_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        )

        labels = target_enc["input_ids"].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": source_enc["input_ids"].squeeze(),
            "attention_mask": source_enc["attention_mask"].squeeze(),
            "labels": labels,
        }


# ============================================
# R-Drop Loss
# ============================================
def rdrop_loss(logits1, logits2, labels, alpha=0.5, label_smoothing=0.05):
    """
    R-Drop: Regularized Dropout
    同じ入力を2回forwardし、出力分布のKL divergenceを最小化
    → dropout由来のバリアンスを減らし、汎化性能を向上

    【効果】 低リソース翻訳タスクで+0.5-1.0 BLEU の改善が報告されている
    """
    import torch.nn.functional as F

    # Standard CE loss (average of two passes)
    ce_loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=label_smoothing)
    ce1 = ce_loss_fn(logits1.view(-1, logits1.size(-1)), labels.view(-1))
    ce2 = ce_loss_fn(logits2.view(-1, logits2.size(-1)), labels.view(-1))
    ce_loss = (ce1 + ce2) / 2

    # KL divergence between two forward passes
    p = F.log_softmax(logits1, dim=-1)
    q = F.log_softmax(logits2, dim=-1)
    # Symmetric KL
    kl1 = F.kl_div(p, q.exp(), reduction="batchmean")
    kl2 = F.kl_div(q, p.exp(), reduction="batchmean")
    kl_loss = (kl1 + kl2) / 2

    return ce_loss + alpha * kl_loss


# ============================================
# Training Loop
# ============================================
class FinetuneTrainer:
    def __init__(self, config: FinetuneConfig):
        self.config = config
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.global_step = 0

    def train(self):
        print("=" * 60)
        print("Fine-tuning Pre-trained Akkadian Model")
        print("=" * 60)

        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

        # --- Data ---
        train_df, val_df = build_training_data(self.config)

        # --- Model ---
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        print(f"\nLoading pre-trained model: {self.config.model_path}")
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_path)
        model = model.to(self.config.device)

        num_params = sum(p.numel() for p in model.parameters())
        print(f"Model parameters: {num_params:,}")
        print(f"Device: {self.config.device}")

        # --- Augmenter ---
        augmenter = None
        if self.config.use_back_translation_noise:
            augmenter = InputNoiseAugmenter(prob=self.config.noise_prob, seed=self.config.seed)
            print("Input noise augmentation: ENABLED")

        # --- Datasets ---
        train_dataset = AkkadianDataset(train_df, tokenizer, self.config, augmenter=augmenter, is_train=True)
        val_dataset = AkkadianDataset(val_df, tokenizer, self.config, is_train=False)

        from torch.utils.data import DataLoader
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True, num_workers=2, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False, num_workers=2, pin_memory=True)

        # --- Optimizer (異なるLR for encoder/decoder) ---
        # Encoder: さらに小さいLR（事前学習の知識を保持）
        # Decoder: 通常のLR（翻訳出力を調整）
        encoder_params = []
        decoder_params = []
        other_params = []

        for name, param in model.named_parameters():
            if "encoder" in name:
                encoder_params.append(param)
            elif "decoder" in name:
                decoder_params.append(param)
            else:
                other_params.append(param)

        optimizer = torch.optim.AdamW([
            {"params": encoder_params, "lr": self.config.learning_rate * 0.5},  # Encoder: 半分のLR
            {"params": decoder_params, "lr": self.config.learning_rate},
            {"params": other_params, "lr": self.config.learning_rate},
        ], weight_decay=self.config.weight_decay)

        # --- Scheduler ---
        total_steps = (len(train_loader) // self.config.gradient_accumulation_steps) * self.config.epochs
        warmup_steps = int(total_steps * self.config.warmup_ratio)

        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, LinearLR, SequentialLR

        # Warmup + Cosine
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
        cosine_scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=total_steps - warmup_steps, T_mult=1)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

        print(f"\nTotal steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}")
        print(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")

        # --- Training Loop ---
        for epoch in range(self.config.epochs):
            epoch_start = time.time()
            print(f"\n{'='*60}")
            print(f"Epoch {epoch+1}/{self.config.epochs}")
            print(f"{'='*60}")

            # Train
            train_loss = self._train_epoch(model, train_loader, optimizer, scheduler, epoch)
            print(f"Train Loss: {train_loss:.4f}")

            # Validate
            val_loss = self._validate(model, val_loader)
            print(f"Val Loss: {val_loss:.4f}")

            # 生成サンプルを表示
            self._show_samples(model, tokenizer, val_df, n=3)

            # エポック時間表示
            elapsed = time.time() - epoch_start
            remaining = elapsed * (self.config.epochs - epoch - 1)
            print(f"Epoch time: {elapsed:.0f}s | Remaining: {remaining/60:.1f}min")

            # Best model check
            if val_loss < self.best_val_loss - self.config.min_delta:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self._save(model, tokenizer, "best")
                print(f"New best model! (val_loss={val_loss:.4f})")
            else:
                self.patience_counter += 1
                print(f"No improvement. Patience: {self.patience_counter}/{self.config.patience}")

            # Early stopping
            if self.patience_counter >= self.config.patience:
                print("Early stopping triggered!")
                break

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Save final
        self._save(model, tokenizer, "final")

        # Evaluate best model
        print("\n" + "=" * 60)
        print("Evaluating best model...")
        self._evaluate_best(val_df)

    def _train_epoch(self, model, loader, optimizer, scheduler, epoch=0):
        model.train()
        total_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1} Train", leave=True)
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(self.config.device)
            attention_mask = batch["attention_mask"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)

            if self.config.use_rdrop:
                # R-Drop: 2回forward
                out1 = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                out2 = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = rdrop_loss(
                    out1.logits, out2.logits, labels,
                    alpha=self.config.rdrop_alpha,
                    label_smoothing=self.config.label_smoothing
                )
            else:
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

            loss = loss / self.config.gradient_accumulation_steps
            loss.backward()

            total_loss += loss.item() * self.config.gradient_accumulation_steps
            num_batches += 1

            if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.config.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                self.global_step += 1

            # プログレスバーにloss/lrを表示
            avg = total_loss / num_batches
            lr = optimizer.param_groups[0]["lr"]
            pbar.set_postfix(loss=f"{avg:.4f}", lr=f"{lr:.2e}", step=self.global_step)

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _validate(self, model, loader):
        model.eval()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(loader, desc="Validation", leave=True)
        for batch in pbar:
            input_ids = batch["input_ids"].to(self.config.device)
            attention_mask = batch["attention_mask"].to(self.config.device)
            labels = batch["labels"].to(self.config.device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            num_batches += 1
            pbar.set_postfix(val_loss=f"{total_loss / num_batches:.4f}")

        return total_loss / max(1, num_batches)

    @torch.no_grad()
    def _show_samples(self, model, tokenizer, val_df, n=3):
        """検証データのサンプル翻訳を表示"""
        model.eval()
        prefix = "translate Akkadian to English: "

        samples = val_df.sample(n=min(n, len(val_df)), random_state=self.global_step)

        print(f"\n--- Sample Translations ---")
        for i, (_, row) in enumerate(samples.iterrows()):
            src = prefix + str(row["transliteration"])
            ref = str(row["translation"])

            inputs = tokenizer(src, max_length=512, truncation=True, return_tensors="pt").to(self.config.device)
            outputs = model.generate(
                **inputs, max_new_tokens=256, num_beams=4, length_penalty=1.3, early_stopping=True
            )
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True)

            print(f"  [{i+1}] SRC:  {src[:120]}...")
            print(f"       REF:  {ref[:120]}...")
            print(f"       PRED: {pred[:120]}...")
            print()
        print(f"--- End Samples ---\n")

    def _save(self, model, tokenizer, tag):
        path = Path(self.config.output_dir) / tag
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(path)
        tokenizer.save_pretrained(path)
        print(f"Saved to {path}")

    def _evaluate_best(self, val_df):
        """ベストモデルでBLEU/chrF++を計算"""
        import sacrebleu
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

        best_path = Path(self.config.output_dir) / "best"
        if not best_path.exists():
            print("No best model found")
            return

        tokenizer = AutoTokenizer.from_pretrained(best_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(best_path).to(self.config.device)
        model.eval()

        preprocessor = AkkadianPreprocessor()
        prefix = "translate Akkadian to English: "

        predictions = []
        references = []

        for _, row in val_df.iterrows():
            src = prefix + str(row["transliteration"])
            ref = str(row["translation"])

            inputs = tokenizer(src, max_length=512, truncation=True, return_tensors="pt").to(self.config.device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs, max_new_tokens=512, num_beams=8, length_penalty=1.3, early_stopping=True
                )
            pred = tokenizer.decode(outputs[0], skip_special_tokens=True)
            predictions.append(pred)
            references.append(ref)

        bleu = sacrebleu.corpus_bleu(predictions, [references])
        chrf = sacrebleu.corpus_chrf(predictions, [references], word_order=2)
        geo = math.sqrt(max(0.01, bleu.score) * max(0.01, chrf.score))

        print(f"\nFinal Evaluation:")
        print(f"  BLEU:      {bleu.score:.2f}")
        print(f"  chrF++:    {chrf.score:.2f}")
        print(f"  Geo Mean:  {geo:.2f}")


# ============================================
# HuggingFace Trainer版（代替）
# ============================================
def train_with_hf_trainer(config: FinetuneConfig):
    """
    HuggingFace Trainerを使った安定版
    上のカスタムトレーナーの代替として使用可能
    """
    from transformers import (
        AutoTokenizer, AutoModelForSeq2SeqLM,
        DataCollatorForSeq2Seq,
        Seq2SeqTrainingArguments, Seq2SeqTrainer
    )
    from datasets import Dataset
    import sacrebleu

    # VRAM フラグメンテーション防止 (PyTorchエラーメッセージ推奨設定)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    # Data
    train_df, val_df = build_training_data(config)

    # Model
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(config.model_path)

    # HF Dataset
    train_hf = Dataset.from_pandas(train_df[["transliteration", "translation"]])
    val_hf = Dataset.from_pandas(val_df[["transliteration", "translation"]])

    prefix = "translate Akkadian to English: "

    def preprocess(examples):
        inputs = [prefix + str(t) for t in examples["transliteration"]]
        targets = [str(t) for t in examples["translation"]]
        model_inputs = tokenizer(inputs, max_length=config.max_source_length, truncation=True)
        labels = tokenizer(targets, max_length=config.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_tok = train_hf.map(preprocess, batched=True)
    val_tok = val_hf.map(preprocess, batched=True)

    # Metrics (sacrebleuを直接使用 — Kaggle Notebookにプリインストール済み)
    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        decoded_preds = [p.strip() for p in decoded_preds]
        decoded_labels = [l.strip() for l in decoded_labels]

        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels])
        chrf = sacrebleu.corpus_chrf(decoded_preds, [decoded_labels], word_order=2)

        bleu_score = bleu.score
        chrf_score = chrf.score
        geo_mean = math.sqrt(max(0.01, bleu_score) * max(0.01, chrf_score))

        return {"chrf": chrf_score, "bleu": bleu_score, "geo_mean": geo_mean}

    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    args = Seq2SeqTrainingArguments(
        output_dir=config.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=config.learning_rate,
        per_device_train_batch_size=max(1, config.batch_size // 2),  # 4→2: OOM対策
        per_device_eval_batch_size=1,                                 # generate時はメモリ倍増するため最小に
        gradient_accumulation_steps=config.gradient_accumulation_steps * 2,  # 2→4: 有効バッチ維持
        gradient_checkpointing=True,                                  # ★活性化メモリ ~50% 削減 (最大効果)
        weight_decay=config.weight_decay,
        num_train_epochs=config.epochs,
        predict_with_generate=True,
        generation_max_length=config.max_target_length,
        generation_num_beams=2,                                       # 4→2: 評価時 beam search メモリ削減
        fp16=False,  # ByT5はFP16で不安定
        bf16=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="geo_mean",
        greater_is_better=True,
        logging_steps=25,
        warmup_ratio=config.warmup_ratio,
        label_smoothing_factor=config.label_smoothing,
        dataloader_pin_memory=False,                                  # RAM→VRAM 転送バッファ削減
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_tok,
        eval_dataset=val_tok,
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("Starting HF Trainer fine-tuning...")
    trainer.train()
    trainer.save_model(f"{config.output_dir}/hf_best")
    tokenizer.save_pretrained(f"{config.output_dir}/hf_best")
    print("Training complete!")


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    config = FinetuneConfig()

    # 方法1: カスタムトレーナー（R-Drop対応）
    trainer = FinetuneTrainer(config)
    trainer.train()

    # 方法2: HF Trainer（より安定、compute_metrics付き）
    # train_with_hf_trainer(config)
