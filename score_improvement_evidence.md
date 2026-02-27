# スコアアップ方針 エビデンスまとめ

作成日: 2026-02-24
対象コンペ: Deep Past Challenge - Translate Akkadian to English
評価指標: BLEU と chrF++ の幾何平均

---

## 0. 現在のリーダーボード構造

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`

| Tier | スコア範囲 | 状況 |
|------|-----------|------|
| **Top tier** | 36.5–38.1 | 非公開の Old Assyrian データを独自入手 |
| **Competitive** | 35.1–36.4 | 公開モデル + 最適化の組み合わせ |
| **Copy-paste** | 34.9–35.0 | Assia のモデルをそのまま使用 |
| **Baseline** | < 34.9 | それ以外 |

> 「100s of competitors が 35.1 に集中しており、全員が同じモデル (Assia Benkedia の byt5-akkadian-optimized-34x) の変種を使用している」

---

## 1. ベースモデルの選択【実装済み】

### 結論: mattiaangeli/byt5-akkadian-mbr を使用する

**出典:** `top_notebooks/akkadiam-exemple_lb35.4.ipynb`
- このノートブックは `mattiaangeli/byt5-akkadian-mbr/pytorch/default/6` を使用して LB 35.4 を達成
- モデルパラメータ数: 581,653,248（ByT5-base 相当）
- 実際に Kaggle で動作することをログが確認: `GPU: Tesla T4 / GPU Memory: 15.64 GB`

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
- Assia Benkedia のモデル (34.9) は実際には 3 モデルの重み平均アンサンブル
  - `/kaggle/input/byt5-akk-gap-sentence-v4-cp-final`
  - `/kaggle/input/byt5-akkadian-model`
  - `/kaggle/input/byt5-base-big-data2`
- `mattiaangeli/byt5-akkadian-mbr` はこれに MBR デコーディングを加えて 35.4 を実現

**現在のコード:** `run_training.py` → `config.model_path = "/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr/pytorch/default/6"`

---

## 2. 前処理（preprocessing）【実装済み・要確認】

### 結論: 前処理の精度が スコアの 95% を決める

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> Jack（2位）: 「95% は preprocessing/formatting。EVERY document in train.csv を手動でレビューした。If formatting is off, especially on translations, nothing else matters.」

### 2-1. ḫ / Ḫ → h / H 変換

**出典:** `discussions/discussion-665949-how-to-handle-dot-h.md`

実験結果の表:

| アプローチ | LB スコア |
|-----------|---------|
| ḫ/Ḫ を保持、テストデータ変更なし | 34.0 |
| ḫ/Ḫ を保持、テストに H バリアント適用 | 34.0+ |
| テストの h/H を ḫ/Ḫ に変換 | 34.0-- |
| **訓練データの ḫ/Ḫ を h/H に変換** | **33.5** |

**出典:** `data/deep-past-challenge-data.md` (Dataset Instructions)
> 「Note: Training data has Ḫ ḫ but the test data has only H h. Simple substitution: Ḫ ḫ → H h」

**出典:** `discussions/compiled-discussions-deep-past-challenge.md`
- Jack の回答: 「ḫ / Ḫ を h / H に変換する」（最終的な結論）

**判断:** テストデータに ḫ が存在しないため、訓練・入力両方で h に統一することが正解。ただし実験では 33.5（悪化）とも出ており、適用タイミング（入力のみ or 訓練も）が重要。

**現在のコード:** `train_finetune_pretrained.py` の `AkkadianPreprocessor._normalize_chars()` で `ḫ→h / Ḫ→H` 変換を実施済み。

### 2-2. Gap タグの処理

**出典:** `discussions/two-stumbling-blocks-akkadian-mt.md`
- `x` = 1つの破損サイン
- `x x x x` または `...` = より大きな欠落
- すべての損傷を `<gap>` に統一
- `<big_gap>` タグは保持（削除しない）

**出典:** `discussions/dataset-update-mind-the-gaps.md` (Kaggle スタッフ Ryan Holbrook による公式アップデート)
- `<gap>` の前後にスペースを追加
- `PN` → `<gap>` に変換

**出典:** `discussions/discussion-664948-gap-big_gap-tags.md` (16位 emoji_people✌ の実験)
- gap 処理の修正により: LB 31.3 → 32.3 に改善（+1.0）
- `<gap>`/`<big_gap>` の適切な処理が大きく寄与

**現在のコード:** `train_finetune_pretrained.py` の `AkkadianPreprocessor` で実施済み。

### 2-3. 分数 (Fractions) の処理

**出典:** `discussions/discussion-664795-how-to-handle-examples.md`
- Adam Anderson（ホスト）の公式回答: fractions は Unicode フォーム (2 ½) で保持
- 形式: `2 ½`（スペースあり）、`2½` ではない

**出典:** `discussions/discussion-665101-unicode-fractions-vs-decimals.md` (1位 Hrithik Reddy の質問)
> 「decimal → Unicode fraction への変換後も LB スコアが変わらない」
> → BLEU と chrF++ は数値精度より n-gram マッチを重視。fractions が全体の <5% なので影響は限定的

**判断:** 変換しても効果は小さい。コスト低いため実施する価値はあるが、優先度低。

**出典:** `discussions/two-stumbling-blocks-akkadian-mt.md`
- 許可文字リストに ½ ⅓ ⅔ ¼ ⅚ ⅙ が含まれる

### 2-4. Determinatives の処理

**出典:** `data/deep-past-challenge-data.md`
- `{d}` `{ki}` `{tug₂}` などのカーリーブラケット内の決定詞はそのまま保持
- `(d)UTU` → `{d}UTU` に変換する（Adam Anderson 公式回答）

**出典:** `discussions/discussion-664795-how-to-handle-examples.md`
- `(fem. plur.)` などの近代的な挿入は削除

### 2-5. 許可文字リスト

**出典:** `discussions/two-stumbling-blocks-akkadian-mt.md` （Adam Anderson 提供の公式リスト）

Transliterations で許可される文字:
```
a A i I u U m M š Š n N b B r R t T l L k K G g í Í D d Ù ù á Á . ú Ú p P e E h H q Q
1 ṣ Ṣ é É < > à À 4 z Z s S ì Ì 5 _ 2 0 ½ w W 3 { } ṭ Ṭ 6 ⅓ 8 ⅔ 7 è È ⅚ 9 ¼ ! + ⅙ ı … ş İ :
```

Translations で許可される文字:
```
' ? e E a A i I t T n N s S o O r R l L h H u U m M d D F f š Š - p P w W b B g G y Y . K k ,
C c v ā 1 ) ( < > z Z _ Q q 2 ī ṭ Ṭ 0 : 3 ½ 5 ; x ē 4 ū 6 ṣ Ṣ ⅓ 8 ' ! 7 j J ⅔ " " 9 – ⅚ ¼ ⅙ " ' ı — [ ] ğ â + à ş
```

---

## 3. 学習データ拡張【部分実装・最重要】

### 3-1. Sentences_Oare_FirstWord_LinNum.csv【実装済み・デフォルト有効】

**出典:** `data/deep-past-challenge-data.md`
> 「An aid to aligning translations at the sentence level for the data in train.csv. Indicates the first word of each sentence and its location on the tablet.」

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
- 9,782 sentence-level エントリ（train.csv の 1,561 の約 6 倍）
- ✅ SAFE データソースとして明記

**サンプルデータ確認:** `data/Sentences_Oare_FirstWord_LinNum.csv` の最初の行
- `translation` 列に英語翻訳あり
- `text_uuid` で train.csv と紐付け可能

**現在のコード:** `config.use_sentences_data = True` がデフォルト

### 3-2. published_texts.csv【未使用・中優先度】

**出典:** `data/deep-past-challenge-data.md`
> 「About 8,000 transliterations of Old Assyrian texts together with metadata fields...」

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
- ⚠️ CAUTION: 7,953 samples, unknown mix（安全だが品質不明）
- `AICC_translation` 列: 最初に公開されたオンライン機械翻訳の URL（品質は低い可能性）
- `transliteration` 列: クリーン版

**判断:** `AICC_translation` は URL であり翻訳テキストではない。`note` や `interlinear_commentary` 列にテキストがある可能性あり。要確認。
→ すぐ使えるクリーンな翻訳テキスト列が `published_texts.csv` には**存在しない可能性が高い**。

**現在のコード:** `config.use_published_texts = True` で有効化可能（`extract_publications.py` の `PublishedTextsExtractor` が `AICC_translation` と `transliteration` 列を使用）。

### 3-3. publications.csv からの翻訳ペア抽出【未使用・最高優先度・高コスト】

**出典:** `data/deep-past-challenge-data.md`
> 「Contains the raw text of about 880 scholarly publications containing translations from Old Assyrian into multiple modern languages.」
> 「Suggested Workflow for Building Additional Training Data: Locate each text and its translation using document identifiers...」

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「Top tier (36.5-38.1) = private Old Assyrian data」
> 「Custom training data (3,000-5,000 clean pairs) が 35.1 の壁を破る唯一の方法」
> 「Top competitors manually extracted 3,000-5,000 pairs from publications.csv (40-100 hrs)」

**スコア分布との関係:**
- publications.csv 未使用: ~35.1 の壁
- 3,000-5,000 ペア抽出・使用: 36.5+ 圏に到達

**判断:** このデータ抽出が Top tier と Competitive tier の決定的な差。自動抽出（正規表現 or LLM）で一部でも取得できれば大きなアドバンテージ。

**現在のコード:**
- `extract_publications.py`: 正規表現ベース抽出（`PublicationsExtractor`）実装済み
- `extract_publications.py`: LLM ベース抽出（`LLMPublicationsExtractor`）実装済み
- `run_training.py --mode extract_llm`: ローカル PC で実行可能
- `run_training.py --extra_data_csv`: 抽出済み CSV を学習に使用

### 3-4. ORACC / EvaCun データ【禁止】

**出典:** `discussions/discussion-663357-other-public-data.md` (Adam Anderson 公式警告)
> 「ORACC データは Neo-Assyrian (911-539 BCE)、コンペは Old Assyrian (1950-1750 BCE)。1,000年のギャップがある。異なる言語使用法。使用は推奨されない。」
> 「Modern English を構築する際に Middle English も含めますか？おそらくそうではない。」

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「Domain Mismatch: EvaCun = ORACC Data ❌ 訓練に使用しない」

**判断:** 絶対に使用しない。

---

## 4. 推論最適化【部分実装】

### 4-1. MBR (Minimum Bayes Risk) デコーディング【実装済み・効果大】

**出典:** `top_notebooks/akkadiam-exemple_lb35.4.ipynb`
- LB 35.4 を達成した推論コードが MBR を実装
- 実装詳細:
  - ビーム候補: `mbr_num_beam_cands=4`
  - サンプリング候補: `mbr_num_sample_cands=2`（top_p=0.9, temperature=0.7）
  - プール最大: `mbr_pool_cap=32`
  - スコアリング: chrF++ による各候補の比較
  - 選択: 他の候補との平均 chrF++ スコアを最大化する候補

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「MBR Decoding (Hikari_30): 20 の diverse candidates を生成、chrF++ で各候補をスコアリング、consensus winner を選択。~3-4x slower inference。Only 1 person testing publicly.」

**判断:** LB 35.4 の実績あり。時間はかかるが 9 時間制限内で使用可能。

**現在のコード:** `inference_advanced.py` の `InferenceEngine` で実装済み。`config.use_mbr = True` で有効化。

### 4-2. Beam Search パラメータ【実装済み・効果確認済み】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`

最適設定（コミュニティ実験結果）:
```python
num_beams: 8           # 4 より大幅改善
max_new_tokens: 512    # 長い翻訳に対応
early_stopping: True
```

**出典:** `top_notebooks/akkadiam-exemple_lb35.4.ipynb`
```python
num_beams = 8
max_new_tokens = 512
length_penalty = 1.3
early_stopping = True
```

### 4-3. Length Penalty (1.3-1.5)【実装済み・+0.1】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`

| length_penalty | 結果 |
|---------------|------|
| 1.3 | 35.1 ✅ |
| 1.5 | 35.1 ✅ |
| 1.7 | 35.0 ❌ |

> 「より長く、完全な翻訳を促す。+0.1 の改善。」

**判断:** 1.3 が安全な選択。

**現在のコード:** `inference_advanced.py` → `config.length_penalty = 1.3`

### 4-4. Bucket Batching【実装済み・+0.1】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md` (Sera Ria Gomes の手法)
> 「類似長のサンプルをグループ化。パディング廃棄物を 20-40% 削減。+0.1 の改善。」

**出典:** `top_notebooks/akkadiam-exemple_lb35.4.ipynb`
- `BucketBatchSampler` クラスを実装: `num_buckets=4`
- `use_bucket_batching=True` が設定

**現在のコード:** `inference_advanced.py` に `BucketSampler` を実装済み。

---

## 5. 学習設定【実装済み】

### 5-1. 確認された最適設定

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`（コミュニティ知識の集約）

```python
epochs: 10-15      # 26+ は過学習（明記）
MAX_LENGTH: 512    # 256 は不十分（明記）
BATCH_SIZE: 4
GRADIENT_ACCUMULATION_STEPS: 4
LEARNING_RATE: 5e-5
FP16: False        # Critical（ByT5 は FP16 で NaN が出る）
```

**出典:** `top_notebooks/dpc-starter-train.ipynb`
```python
fp16=False     # NaN エラー防止
per_device_train_batch_size=4   # メモリ削減のため 8→4
gradient_accumulation_steps=2   # 有効バッチサイズを 8 に保つ
```

**出典:** `discussions/discussion-664948-gap-big_gap-tags.md` (16位 ✌の実験)
- MAX_LENGTH を 385 → 512 に増加: LB 32.8 → 33.3（+0.5）
- 512 文字を超える 94 サンプルを手動でアライメント調整

**現在のコード:** `FinetuneConfig` → `epochs=5`, `batch_size=4`, `label_smoothing=0.05`
  ※ epochs は事前学習済みモデルのファインチューニングなので 5 は適切（フルトレーニングの 10-15 とは別物）

---

## 6. 失敗した手法（時間を無駄にしない）

### 6-1. Onomasticon 固有名詞置換【効果ゼロ】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「5,973 name mappings を実装。期待値: +0.5 to +1.0。実際の結果: 34.9 → 34.9（0.0 gain）」

**出典:** `discussions/discussion-664905-personal-name-spelling-inconsistency.md` (Reki, 20位)
- 個人名の不一致率 26.7% (3,041 名前)
- 正規化しても LB 改善なし

**判断:** 実装不要。

### 6-2. Submission Blending【効果ゼロ】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「Assia's model が 100% dominated。0.0 gain。」

### 6-3. AKK-300m モデル【完全失敗】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「`<big_gap>` トークンのみ出力。間違った dialect mix。64 token context window（vs ByT5 の 512）。Kaggle 環境では利用不可。」

### 6-4. Hyperparameter Tuning (Optuna)【効果わずか】

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「20 combinations tested。Best validation: 25.97 vs baseline 25.58。実装せず。」

### 6-5. BetterTransformer【Kaggle で利用不可】

**出典:** `top_notebooks/akkadiam-exemple_lb35.4.ipynb`
- `use_better_transformer=True` と設定されているが、ログに実際の効果確認なし

**出典:** `discussions/discussion_672511_community_knowledge_synthesis.md`
> 「BetterTransformer: Not accessible on Kaggle環境」

---

## 7. 品質リスク・注意事項

### 7-1. 過学習（Overfitting）の警告

**出典:** `discussions/discussion_668619_probing_leaderboard_models.md` (Aaron Bornstein, 16位)
> 「高スコアモデル (34+) は ~60% translation, ~40% memorization。Public LB (34%) ≠ Private LB (67%)。corpus-specific templates を悪用している。」

具体例:
- モデルA (The Parrot): スコア 34.2 → "The City", "Silver", "Merchant" を hallucinate
- モデルB (The Domain Expert): スコア 11.8 → 意味的に正確な翻訳

**判断:** Private LB では意味的忠誠性が重要。過学習を避けるためエポック数は 15 以下に制限。

### 7-2. 訓練データの品質問題

**出典:** `discussions/discussion-663849-incomplete-translations.md` (Angantyr)
> 「163/1,561 samples (~10%) に不完全な翻訳。`len(transliteration) > len(translation)` パターン。」

**判断:** 不完全なサンプルをフィルタリングするか重みを下げる価値あり。現在のコードでは品質フィルタあり。

### 7-3. データの不整合

**出典:** `discussions/two-stumbling-blocks-akkadian-mt.md` (Adam Anderson)
- 固有名詞の翻訳が版によって不一致（Šu-Kūbim vs Šu-Kūbum）
- これは intentional（学術的規約の違い）であり、解決策なし

---

## 8. 推奨アクション優先順位

| 優先度 | アクション | 期待スコア上昇 | エビデンス |
|--------|-----------|--------------|-----------|
| ★★★ 最高 | publications.csv からの翻訳ペア抽出（LLM使用） | +1.5〜+3.0 | discussion_672511: 「Top tier と Competitive の差」 |
| ★★★ 最高 | MBR デコーディング有効化 | +0.3〜+0.5 | akkadiam-exemple_lb35.4.ipynb で LB 35.4 実証 |
| ★★ 高 | ファインチューニング後に推論を最適化（beam=8, len_penalty=1.3） | +0.1〜+0.2 | discussion_672511: 実験データ |
| ★★ 高 | Bucket Batching 有効化 | +0.1 | discussion_672511: Sera Ria Gomes の手法 |
| ★ 中 | 前処理の精度向上（許可文字リストで精査） | 不明（Jack: 「95%は前処理」） | two-stumbling-blocks-akkadian-mt.md |
| ★ 中 | Sentences_Oare_FirstWord_LinNum.csv の活用 | +0.2〜+0.5 | discussion_672511: ✅ SAFE データ、9,782 件 |
| ▲ 低 | published_texts.csv の活用（翻訳列の品質要確認） | 不明 | discussion_672511: ⚠️ CAUTION |

---

## 9. 現在のコードの実装状態まとめ

| 機能 | 実装状況 | 有効化方法 |
|------|---------|-----------|
| mattiaangeli/byt5-akkadian-mbr の使用 | ✅ 実装済み | デフォルト |
| ḫ→h 前処理 | ✅ 実装済み | デフォルト |
| Gap タグ処理 | ✅ 実装済み | デフォルト |
| Sentences CSV 活用 | ✅ 実装済み | デフォルト |
| MBR デコーディング | ✅ 実装済み | `use_mbr=True` |
| Bucket Batching | ✅ 実装済み | `use_bucket_batching=True` |
| Length Penalty (1.3) | ✅ 実装済み | デフォルト |
| num_beams=8 | ✅ 実装済み | デフォルト |
| publications.csv 正規表現抽出 | ✅ 実装済み | `--use_publications` |
| publications.csv LLM 抽出 | ✅ 実装済み | `--mode extract_llm` |
| published_texts.csv 活用 | ✅ 実装済み | `--use_published_texts` |
| Gradient Checkpointing (OOM対策) | ✅ 実装済み | HF Trainer モード |
| ORACC/EvaCun データ | ❌ 使用禁止 | — |
| Onomasticon 固有名詞置換 | ❌ 未実装（効果ゼロのため） | — |

---

## 10. 参照ファイル一覧

| ファイル | 内容 |
|---------|------|
| `discussions/discussion_672511_community_knowledge_synthesis.md` | コミュニティ知識の最重要まとめ。スコア分布、実験結果、推奨スタック |
| `discussions/two-stumbling-blocks-akkadian-mt.md` | Adam Anderson 公式: 前処理の詳細、許可文字リスト |
| `discussions/discussion-665949-how-to-handle-dot-h.md` | ḫ→h 変換の実験データ |
| `discussions/discussion-664948-gap-big_gap-tags.md` | Gap 処理の実験データ（LB 31.3→33.3） |
| `discussions/discussion-663357-other-public-data.md` | ORACC データの使用禁止警告 |
| `discussions/discussion_668619_probing_leaderboard_models.md` | 過学習リスクの警告 |
| `discussions/discussion-664905-personal-name-spelling-inconsistency.md` | Onomasticon 置換が効果なし |
| `discussions/dataset-update-mind-the-gaps.md` | データセット更新の公式通知 |
| `top_notebooks/akkadiam-exemple_lb35.4.ipynb` | LB 35.4 の完全実装コード（MBR、BucketBatching） |
| `top_notebooks/dpc-starter-train.ipynb` | ベースライン学習コード（FP16=False 等の注意点） |
| `data/deep-past-challenge-data.md` | データセット公式説明（Suggested Workflow 含む） |
| `competition_info/deep-past-challenge.md` | コンペ概要、評価指標の詳細 |
