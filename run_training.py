"""
Kaggle Notebook ランチャー
============================================
このファイルをKaggle NotebookのCode Cellにコピーして実行するか、
ローカル環境で python run_training.py として実行します。

【セットアップ（Kaggle Notebook）】
1. Add Data: deep-past-initiative-machine-translation
2. Add Model: mattiaangeli/byt5-akkadian-mbr/pytorch/default/6
3. Accelerator: GPU T4 x2
4. Internet: OFF
5. このスクリプトファイルをUtility Scriptsとしてアタッチ

【セットアップ（ローカル PC）】
1. pip install torch transformers datasets sacrebleu scikit-learn pandas numpy tqdm
2. data/ フォルダにコンペデータを配置
3. python run_training.py --mode finetune --local

【LLMデータ抽出（ローカル PC専用）】
1. pip install torch transformers  (GPUが必要)
2. python run_training.py --mode extract_llm --local
3. python run_training.py --mode finetune --local --extra_data_csv output/llm_extracted_pairs.csv
"""

import os
import sys
import argparse


def setup_kaggle_paths():
    """Kaggle環境のパス設定"""
    return {
        "input_dir": "/kaggle/input/deep-past-initiative-machine-translation",
        "model_path": "/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr/pytorch/default/6",
        "output_dir": "/kaggle/working",
    }


def setup_local_paths():
    """ローカル環境のパス設定"""
    base = os.path.dirname(os.path.abspath(__file__))
    return {
        "input_dir": os.path.join(base, "data"),
        "model_path": "mattiaangeli/byt5-akkadian-mbr",  # HuggingFaceから自動DL
        "output_dir": os.path.join(base, "output"),
    }


def run_finetune(paths, use_publications=False, use_published_texts=False,
                 use_hf_trainer=False, extra_data_csv=""):
    """
    Script 2: 事前学習済みモデルのファインチューニング
    【推奨】最もスコアが高くなる可能性が高い
    """
    print("=" * 60)
    print("Mode: Fine-tune Pre-trained Akkadian Model")
    print("=" * 60)

    from train_finetune_pretrained import FinetuneConfig, FinetuneTrainer, train_with_hf_trainer

    config = FinetuneConfig()
    config.input_dir = paths["input_dir"]
    config.model_path = paths["model_path"]
    config.output_dir = os.path.join(paths["output_dir"], "finetuned-akkadian")
    config.use_publications = use_publications
    config.use_published_texts = use_published_texts
    config.extra_data_csv = extra_data_csv

    if use_hf_trainer:
        print("Using HuggingFace Trainer (stable version)")
        train_with_hf_trainer(config)
    else:
        print("Using Custom Trainer (R-Drop enabled)")
        trainer = FinetuneTrainer(config)
        trainer.train()


def run_byt5_base(paths, use_publications=False, use_published_texts=False,
                  extra_data_csv=""):
    """
    Script 1: ByT5-Base 完全学習
    【アンサンブル用の2番目のモデル】
    """
    print("=" * 60)
    print("Mode: Train ByT5-Base from Scratch")
    print("=" * 60)

    from train_byt5_base import TrainConfig, Trainer

    config = TrainConfig()
    config.input_dir = paths["input_dir"]
    config.output_dir = os.path.join(paths["output_dir"], "byt5-base-akkadian")
    config.use_publications = use_publications
    config.use_published_texts = use_published_texts
    config.extra_data_csv = extra_data_csv

    trainer = Trainer(config)
    trainer.train()


def run_inference(paths, model_dirs=None, use_mbr=True):
    """
    Script 3: 推論パイプライン
    """
    print("=" * 60)
    print("Mode: Advanced Inference")
    print("=" * 60)

    from inference_advanced import InferenceConfig, InferenceEngine

    config = InferenceConfig()
    config.test_data_path = os.path.join(paths["input_dir"], "test.csv")
    config.output_dir = paths["output_dir"]
    config.use_mbr = use_mbr

    # モデルパスの設定
    if model_dirs:
        config.model_paths = model_dirs
    else:
        # デフォルト: 事前学習済みモデル
        config.model_paths = [paths["model_path"]]

    engine = InferenceEngine(config)
    submission = engine.run()
    return submission


def run_extract(paths):
    """
    追加データ抽出のみ実行（正規表現ベース）
    """
    print("=" * 60)
    print("Mode: Extract Additional Data (Regex)")
    print("=" * 60)

    from extract_publications import extract_additional_data

    result = extract_additional_data(
        input_dir=paths["input_dir"],
        use_publications=True,
        use_published_texts=True,
        filter_oa=True,
    )

    if len(result) > 0:
        output_path = os.path.join(paths["output_dir"], "additional_pairs.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        result.to_csv(output_path, index=False)
        print(f"Saved {len(result)} pairs to {output_path}")

    return result


def run_extract_llm(paths, llm_model="Qwen/Qwen2.5-7B-Instruct",
                    extractor_type="local",
                    claude_model="claude-3-5-haiku-20241022",
                    use_batch_api=False,
                    max_pages=None):
    """
    LLM / Claude API ベースのデータ抽出（ローカルPC専用）
    publications.csv から高品質な翻訳ペアを抽出

    extractor_type:
        "local"  : ローカル LLM（Qwen2.5-7B 等、GPU 必要）
        "claude" : Claude API（GPU 不要、ANTHROPIC_API_KEY 必要）
    """
    print("=" * 60)
    if extractor_type == "claude":
        print("Mode: Extract Additional Data (Claude API)")
        print(f"Model: {claude_model}")
        batch_note = " + Batch API (50% discount)" if use_batch_api else ""
        print(f"Mode detail: Standard API{batch_note}")
    else:
        print("Mode: Extract Additional Data (Local LLM)")
        print(f"Model: {llm_model}")
    print("=" * 60)

    if extractor_type == "claude":
        from extract_publications import ClaudeAPIExtractor
        extractor = ClaudeAPIExtractor(
            input_dir=paths["input_dir"],
            model_name=claude_model,
            use_batch_api=use_batch_api,
        )
        output_filename = "claude_extracted_pairs.csv"
    else:
        from extract_publications import LLMPublicationsExtractor
        extractor = LLMPublicationsExtractor(
            input_dir=paths["input_dir"],
            model_name=llm_model,
        )
        output_filename = "llm_extracted_pairs.csv"

    result = extractor.extract_all(max_pages=max_pages, filter_oa=True)

    if len(result) > 0:
        output_path = os.path.join(paths["output_dir"], output_filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        result.to_csv(output_path, index=False)
        print(f"\nSaved {len(result)} pairs to {output_path}")
        print("このCSVを学習時に使用するには:")
        print(f"  python run_training.py --mode finetune --local --extra_data_csv {output_path}")
    else:
        print("No pairs extracted. Try adjusting parameters or checking publications.csv.")

    return result


def run_full_pipeline(paths, use_publications=False, extra_data_csv=""):
    """
    フルパイプライン: 学習→推論→提出
    """
    print("=" * 60)
    print("FULL PIPELINE")
    print("=" * 60)

    # Step 1: ファインチューニング
    print("\n[Step 1/3] Fine-tuning pre-trained model...")
    run_finetune(paths, use_publications=use_publications,
                 use_hf_trainer=True, extra_data_csv=extra_data_csv)

    # Step 2: ByT5-Base学習（時間があれば）
    # 注: 9時間制限内で両方実行できるか要確認
    # print("\n[Step 2/3] Training ByT5-Base...")
    # run_byt5_base(paths, use_publications=use_publications)

    # Step 3: 推論
    print("\n[Step 2/3] Running inference...")
    finetuned_path = os.path.join(paths["output_dir"], "finetuned-akkadian", "best")
    if os.path.exists(finetuned_path):
        run_inference(paths, model_dirs=[finetuned_path])
    else:
        print("Fine-tuned model not found, using pre-trained model")
        run_inference(paths)

    print("\n[Step 3/3] Done! Check submission.csv")


# ============================================
# Main
# ============================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Akkadian Translation Training Pipeline")
    parser.add_argument("--mode", type=str, default="finetune",
                        choices=["finetune", "byt5base", "inference", "extract", "extract_llm", "full"],
                        help="実行モード")
    parser.add_argument("--local", action="store_true",
                        help="ローカル環境で実行")
    parser.add_argument("--use_publications", action="store_true",
                        help="publications.csv からの追加データ抽出を有効化 (メモリ64GB+推奨)")
    parser.add_argument("--use_published_texts", action="store_true",
                        help="published_texts.csv からの追加データ抽出を有効化")
    parser.add_argument("--extra_data_csv", type=str, nargs='*', default=[],
                        help="追加データCSVのパス。複数指定可 (スペース区切り)。例: --extra_data_csv a.csv b.csv")
    parser.add_argument("--hf_trainer", action="store_true",
                        help="HuggingFace Trainerを使用 (finetune時)")
    parser.add_argument("--no_mbr", action="store_true",
                        help="MBRデコーディングを無効化 (inference時)")
    parser.add_argument("--model_dir", type=str, default=None,
                        help="推論に使用するモデルディレクトリ")
    parser.add_argument("--llm_model", type=str, default="Qwen/Qwen2.5-7B-Instruct",
                        help="ローカルLLM抽出に使用するモデル名 (extract_llm --extractor_type local 時)")
    parser.add_argument("--max_pages", type=int, default=None,
                        help="LLM/Claude抽出で処理する最大ページ数 (extract_llm時、デフォルト=全ページ)")
    parser.add_argument("--extractor_type", type=str, default="local",
                        choices=["local", "claude"],
                        help="extract_llm時の抽出エンジン: local=ローカルLLM(GPU必要) / claude=Claude API(GPU不要)")
    parser.add_argument("--claude_model", type=str, default="claude-3-5-haiku-20241022",
                        help="Claude API抽出に使用するモデル名 (extract_llm --extractor_type claude 時)")
    parser.add_argument("--use_batch_api", action="store_true",
                        help="Claude Batch API を使用してコストを50%%削減 (extract_llm --extractor_type claude 時)")

    args = parser.parse_args()

    # extra_data_csv: リスト → カンマ区切り文字列に変換（トレーニングスクリプトとの互換性維持）
    extra_csv_str = ",".join(args.extra_data_csv) if args.extra_data_csv else ""

    # パス設定
    if args.local:
        paths = setup_local_paths()
    else:
        paths = setup_kaggle_paths()

    os.makedirs(paths["output_dir"], exist_ok=True)

    # 実行
    if args.mode == "finetune":
        run_finetune(
            paths,
            use_publications=args.use_publications,
            use_published_texts=args.use_published_texts,
            use_hf_trainer=args.hf_trainer,
            extra_data_csv=extra_csv_str,
        )

    elif args.mode == "byt5base":
        run_byt5_base(
            paths,
            use_publications=args.use_publications,
            use_published_texts=args.use_published_texts,
            extra_data_csv=extra_csv_str,
        )

    elif args.mode == "inference":
        model_dirs = [args.model_dir] if args.model_dir else None
        run_inference(paths, model_dirs=model_dirs, use_mbr=not args.no_mbr)

    elif args.mode == "extract":
        run_extract(paths)

    elif args.mode == "extract_llm":
        run_extract_llm(
            paths,
            llm_model=args.llm_model,
            extractor_type=args.extractor_type,
            claude_model=args.claude_model,
            use_batch_api=args.use_batch_api,
            max_pages=args.max_pages,
        )

    elif args.mode == "full":
        run_full_pipeline(paths, use_publications=args.use_publications,
                          extra_data_csv=extra_csv_str)
