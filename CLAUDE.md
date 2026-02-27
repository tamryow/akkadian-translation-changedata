# CLAUDE.md

## コンペ概要
- competion_infoフォルダにコンペ詳細あり
- コンペ名: Deep Past Challenge - Translate Akkadian to English
- タスク: AkkadianをEnglishに翻訳
- 評価指標: Geometric Mean of the BLEU and the chrF++ scores
- 締切: 2026-03-24

## データ
- dataフォルダに各データの説明あり
- ターゲット列: `translation`

## 参考情報
- discussionsフォルダ にTipsあり
- top_notebooksフォルダ に上位解法や参考トレーニングブックあり

## コーディング方針
- ベースラインはtop_notebooksフォルダを参考に作成
- https://huggingface.co/Qwen/Qwen3.5-397B-A17BなどのオープンソースLLMの使用も併せて検討
- 特徴量エンジニアリングはfeatures/に分離
- 提出ファイルはsubmissions/に保存