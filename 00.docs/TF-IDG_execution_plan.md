# TF-IDG Execution Plan

> 調査対象: `./TF-IDG/`
> 調査日: 2026-05-02
> 実行日: 2026-05-02 〜 2026-05-03
> 前提: Windows 11 PC で実行する。既存の Python / PyTorch 環境を壊さないため、必ず別の仮想環境で検証する。
> **状態**: 計画 → 実行完了。RTX 3060 Laptop 6GB GPU で **B-revised 路線** (save_memory + xformers + 解像度/step 調整) で動作確認済み。実測値・適用パッチ・残課題は §11 を参照。

---

## 1. Repository Overview

外側の `03.TF-IDG/` はワークスペース、本体は `TF-IDG/` サブディレクトリ（独立した git リポジトリ）。本書のすべてのコマンドは `TF-IDG/` を CWD としている前提で記載する。

### 1.1 Top-level layout (`TF-IDG/`)

| パス | 役割 |
|---|---|
| `run_inference.py` | **推論のメインエントリ**。MVTec データセットを走査し、参照欠陥画像 + マスクから対象画像に欠陥を合成して `./Result/MVTec_few/` に保存する。 |
| `run.sh` / `shell/run.sh` | `nvidia-smi` で空き VRAM 最大の GPU を選んで `CUDA_VISIBLE_DEVICES` を設定し、`run_inference.py` を呼ぶ Bash スクリプト。 |
| `shell/localization.sh` | `anomaly_detection/` の学習・評価ラッパ（Bash）。 |
| `configs/inference.yaml` | 推論設定。`pretrained_model` / `config_file` / `save_memory` / `use_interactive_seg` を保持。 |
| `configs/anydoor.yaml` | AnyDoor (ControlLDM) のモデル設定。**L83 に DINOv2 重みパスがハードコード**。`ldm/modules/encoders/modules.py` がこの YAML を直接読みに行く。 |
| `configs/demo.yaml` | デモ用設定（推論スクリプトは参照していない）。 |
| `requirements.txt` / `environment.yaml` / `cog.yaml` | 依存定義（後述）。 |
| `predict.py` | Replicate 上の AnyDoor 用 Cog ラッパ。**TF-IDG 用ではないため本タスクでは未使用**。 |
| `tool_add_control_sd21.py` | SD21 への ControlNet 重み移植スクリプト。学習時のみ。 |
| `mask_process_demo.py` | マスク処理デモ。 |
| `README.md` | インストール手順。最小限の記述（pip / チェックポイント配置 / `python run_inference.py`）。 |

### 1.2 Sub-packages

- `cldm/` — ControlLDM 本体。
  - `cldm.py` … `ControlLDM`, `ControlNet` 定義
  - `ddim_hacked.py` … TF-IDG 拡張版 DDIM サンプラー（DDIM inversion・energy score・AdaIN・Attention 共有を統合）
  - `model.py` … `create_model`, `load_state_dict`
  - `hack.py` … sliced attention / ログ抑制
  - `logger.py` … 学習用 (PyTorch Lightning) ロガー
- `ldm/` — Stable Diffusion / LDM バックボーン。
  - `ldm/modules/encoders/modules.py:272-277` に `sys.path.append("./dinov2")` と `OmegaConf.load('./configs/anydoor.yaml')` がトップレベルで実行される。**カレントディレクトリ依存があるので CWD は必ず `TF-IDG/` でなければならない**。
- `atten/` — TF-IDG 固有の training-free 寄与。
  - `shareatten.py` … `ShareSelfAttentionControl` と `regiter_attention_editor_ldm`（タイポ意図的）
  - `feature_extraction.py` … サンプリング時に並走する `MyControledUnetmodel`
  - `anomaly_map.py`, `resnet.py`
- `iseg/` — coarse mask refine。`coarse_mask_refine.pth` が同梱済み（リポジトリに含まれる）。
- `dinov2/` — facebookresearch/dinov2 のベンダリング（改変なし）。
- `datasets/`
  - `data_utils.py` … 幾何ヘルパ（`pad_to_square`, `expand_image_mask`, `sobel`, `extract_foreground_mask`, `seg_mask_random_placement_region`, `compose_images`, `get_next_image_index` 他）
  - `base.py` … 学習時 dataset（推論では未使用）
  - `Preprocess/` … `mvimagenet.txt`, `uvo_process.py`
- `anomaly_detection/` — 下流タスク（**学習が走るのはここだけ**）。
  - `train-localization.py`, `test-localization.py`
  - `unet_utils/` … `DiscriminativeSubNetwork` U-Net、`MVTec_Anomaly_Detection` / `MVTecDRAEMTestDataset_partial` データローダ、focal+SSIM ロス、`au_pro_util.py`（AUROC / AP / F1 / PRO / `result.csv` 出力）
- `checkpoint/` — **未作成**。手動配置が必要。

---

## 2. Entry Points

### 2.1 推論 (training-free 生成)

- スクリプト: `run_inference.py`
- 設定: `configs/inference.yaml` → `configs/anydoor.yaml`
- 実行入口（`__main__`）:
  - `dataset_path = "/your/dataset/path"` … **L341 にハードコード**。MVTec ルートに書き換える必要あり。
  - 各 `category/test/{defect_class}/` を走査し `train/good/*.png` と組み合わせる。
  - 出力先: `./Result/MVTec_few/{category}/{test|ground_truth|source}/{defect_class}/`
- 補足: `inference_single_image()` が処理本体。

### 2.2 ダウンストリーム学習 (anomaly localization U-Net)

- 学習: `python anomaly_detection/train-localization.py`
- 評価: `python anomaly_detection/test-localization.py`
- ラッパ: `shell/localization.sh`

### 2.3 ロード時の暗黙エントリ

- `ldm/modules/encoders/modules.py` がインポート時に `./configs/anydoor.yaml` をオープンするため、**プロセス起動時の CWD は `TF-IDG/` 固定**。

### 2.4 設定ファイル

| ファイル | 役割 |
|---|---|
| `configs/inference.yaml` | 推論ランチャー設定 |
| `configs/anydoor.yaml` | ControlLDM/ControlNet/AutoencoderKL/DINOv2 |
| `configs/demo.yaml` | （未使用） |

### 2.5 データセット入口

- 推論: MVTec AD 形式 `<root>/<category>/{train/good, test/<defect>, ground_truth/<defect>}/*.png`
- 学習: `MVTec_Anomaly_Detection`（`anomaly_detection/unet_utils/data_loader.py`）が「推論で生成した擬似欠陥」+ MVTec を読む。

---

## 3. Dependencies

### 3.1 公式想定

- Python: **3.8.5**（README / `environment.yaml`）
- PyTorch: **2.0.0**
- torchvision: **0.15.1**（`environment.yaml` のみ。`requirements.txt` に未記載 → **未記載依存**）
- CUDA: **11.7 系**（`nvidia-cuda-runtime-cu11==11.7.99`, `nvidia-cudnn-cu11==8.5.0.96` などから推定）
- xformers: **0.0.18**（CUDA 11.7 / torch 2.0.0 にピン留め）
- triton: **2.0.0**（Linux 専用のことが多い）

### 3.2 主要ライブラリ（`requirements.txt`）

```
torch==2.0.0
xformers==0.0.18
pytorch_lightning==1.5.0
transformers==4.19.2          # 非常に古い
tokenizers==0.12.1            # transformers に追従
open_clip_torch==2.17.1
timm==0.6.12
albumentations==1.3.0
omegaconf==2.1.1
opencv_python==4.7.0.72
opencv_python_headless==4.7.0.72
opencv_contrib_python==4.3.0.36   # opencv が3つ重複インストールされる
numpy==1.23.1
scipy==1.9.1
Pillow==9.4.0
einops==0.3.0
fvcore==0.1.5.post20221221
torchmetrics==0.6.0
gradio==3.39.0
safetensors==0.2.7
setuptools==66.0.0
share==1.0.4                  # 名前衝突注意 (PyPI に同名の無関係パッケージあり)
submitit==1.5.1               # Linux/Slurm 用
pyemd
geomloss
kornia
```

### 3.3 既存環境と衝突しそうなもの / Windows で問題になりそうなもの

| パッケージ | 想定問題 | 対応方針 |
|---|---|---|
| `torch==2.0.0` + CUDA 11.7 | Windows 用の wheel は配布されているが古い。NVIDIA ドライバ・既存 PyTorch と衝突しやすい。 | **必ず別 venv/conda env**。CUDA は wheel 同梱版が動くため、システム CUDA は不問。 |
| `xformers==0.0.18` | Windows wheel が PyPI に存在しない場合あり。`pip install xformers==0.0.18` が CUDA mismatch で失敗することが多い。 | `save_memory: False` のままにして `enable_sliced_attention()` を呼ばないなら **xformers は実行時に必須ではない**（コード上は import しているが任意経路）。先に xformers 抜きで試す。 |
| `triton==2.0.0` | Windows 公式 wheel なし。`pip install triton` は失敗する想定。 | xformers / torch.compile を使わなければ実害は出ない。インストールから除外。 |
| `submitit==1.5.1` | Slurm 前提。Windows でも import は通るが不要。 | 入れなくても推論・学習に影響なし。除外可。 |
| `transformers==4.19.2` | 2022 年初頭の版。`tokenizers==0.12.1` 同伴で他プロジェクトと激しく衝突する。 | 隔離環境のみで導入。 |
| `pytorch_lightning==1.5.0` | TF-IDG が import するのは `seed_everything`/Trainer 系。lightning 2.x とは API 非互換。 | 1.5.0 を厳守。 |
| `open_clip_torch==2.17.1`, `timm==0.6.12` | 他プロジェクトと衝突しがち。 | 隔離環境内でのみ導入。 |
| `opencv_python` × `opencv_python_headless` × `opencv_contrib_python` | 同居すると ImportError / DLL エラーが出やすい。**Windows で頻発**。 | どれか一つに絞る（GUI 不要なので `opencv-python==4.7.0.72` 単独推奨）。 |
| `share==1.0.4` | PyPI には同名の別物が登録されており、本リポジトリでは実コードから import されていない（`grep` で参照ゼロ）。 | **インストールしない**ほうが安全。 |
| `pyemd` | C 拡張のビルドが必要。Windows では Visual C++ Build Tools が必要。 | 推論パスで参照されない可能性大。一旦保留にし、ImportError が出たら入れる。 |
| `geomloss` | KeOps 依存。Windows サポートが弱い。 | 同上、必要になってから。 |
| `kornia` | 比較的安全。 | OK。 |
| `bash` 必須スクリプト (`run.sh`, `shell/*.sh`) と `nvidia-smi`+`awk` パイプ | PowerShell では動かない。 | `python run_inference.py` を直叩きし、`$env:CUDA_VISIBLE_DEVICES` を手動設定。 |

### 3.4 隠れ依存（コードを読んで判明）

- `sklearn`（`scikit-learn`）— `anomaly_detection/test-localization.py:9`、`atten/shareatten.py:11`（PCA）
- `matplotlib` — `train-localization.py:14`、`mask_process_demo.py`
- `tensorboard` — `unet_utils/tensorboard_visualizer.py`
- `torchvision` — `requirements.txt` には無いが `cldm/`, `ldm/`, `atten/shareatten.py` で使用。**`environment.yaml` の `0.15.1` を採用**。
- `fvcore`, `iopath`, `pycocotools`, `lvis` — `environment.yaml` のみに記載あり。dinov2 由来の依存。dinov2 を import しない経路では不要。

---

## 4. Required Assets

### 4.1 モデル重み

| ファイル | 配置先 | 入手元 |
|---|---|---|
| AnyDoor `epoch=1-step=8687.ckpt` | `./checkpoint/epoch=1-step=8687.ckpt` | ModelScope `damo/AnyDoor` または HuggingFace `xichenhku/AnyDoor` |
| DINOv2 ViT-G/14 `dinov2_vitg14_pretrain.pth` | `./checkpoint/dinov2_vitg14_pretrain.pth` | facebookresearch/dinov2 リポジトリ |
| iseg refiner `coarse_mask_refine.pth` | `./iseg/coarse_mask_refine.pth` | **リポジトリに同梱済み**（DL 不要） |

注意:
- `checkpoint/` は現状未作成。手動で作る必要あり。
- AnyDoor ckpt は数 GB あり、回線次第で時間が掛かる。
- DINOv2 ViT-G/14 重みは約 4.4GB。
- AnyDoor の HuggingFace ページはライセンス同意が必要なことがある。

### 4.2 データセット

- **MVTec AD**（公式入手にメール登録要）。展開後ルート例: `D:/datasets/mvtec_anomaly_detection/`
- 期待構造:
  ```
  <root>/<category>/train/good/*.png
  <root>/<category>/test/<defect_class>/*.png
  <root>/<category>/ground_truth/<defect_class>/*_mask.png
  ```
- `run_inference.py:357-358` がパスを `/test/` → `/ground_truth/` に置換し、ファイル名末尾に `_mask` を付けるだけの単純実装なので、**MVTec のディレクトリ命名規則と完全に一致**していること。**Windows のパス区切り `\` だと文字列置換が失敗する**ので注意（後述リスク）。

### 4.3 出力先

- 推論: `./Result/MVTec_few/<category>/{test,ground_truth,source}/<defect_class>/` を `os.makedirs(..., exist_ok=True)` で作成。
- 学習: `--save_path` 引数（既定 `./anomaly_detection/checkpoints/mvtec/localization`）。
- 学習ログ: `./logs/`（`--log_path`）。

### 4.4 GPU / VRAM 要件

- 解像度 512×512、DDIM 50 ステップ、`save_memory=False` で **24GB 以上推奨**（A6000/A100/RTX 3090〜4090 想定）。
- VRAM が足りない場合は `configs/inference.yaml` で `save_memory: True` にすると fp16 + sliced attention + CPU↔GPU シャトルに切り替わる。**ただしその経路は xformers が必要**になる可能性が高い（`enable_sliced_attention` が呼ばれるため）。
- CPU 実行は実質不可（DDIM inversion の計算量的に現実的でない）。

---

## 5. Environment Strategy

### 5.1 基本方針

- **既存の Python / PyTorch 環境には触れない**。完全に分離した環境を新設する。
- Conda/Miniforge を使うのが安全（`environment.yaml` ベース）。Conda が使えない場合は `python -m venv` でも可。
- requirements.txt をそのまま `pip install -r` するのは **非推奨**（opencv 三重インストール / Linux 限定の `triton` / `share` / `submitit` などが含まれるため）。

### 5.2 推奨インストール順序

1. **環境作成**（後述）
2. **PyTorch (GPU)** を先に入れる。CUDA 11.8 対応の wheel を使う方針:
   ```
   pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
   ```
   - `requirements.txt` は `torch==2.0.0` だが、Windows + CUDA 11.7/11.8 の安定版は 2.0.1。動作差はほぼ無い。要件として 2.0.x。
   - 既存環境を壊さないため、**システム全体の CUDA インストールは不要**（PyTorch の wheel に同梱された CUDA を使う）。
3. **TF-IDG 必須ライブラリ**（厳守バージョンのみ）
   ```
   pip install \
     pytorch_lightning==1.5.0 \
     omegaconf==2.1.1 \
     einops==0.3.0 \
     transformers==4.19.2 \
     tokenizers==0.12.1 \
     open_clip_torch==2.17.1 \
     timm==0.6.12 \
     albumentations==1.3.0 \
     numpy==1.23.1 \
     scipy==1.9.1 \
     Pillow==9.4.0 \
     fvcore==0.1.5.post20221221 \
     safetensors==0.2.7 \
     torchmetrics==0.6.0 \
     opencv-python==4.7.0.72 \
     kornia
   ```
4. **任意** (xformers / sliced attention を使うなら):
   ```
   pip install xformers==0.0.22  # cu118 対応の最寄り版 (0.0.18 は cu118 無し)
   ```
   失敗するなら xformers 抜きで `save_memory: False` 運用。
5. **追加で必要になったら入れる**（先には入れない）: `pyemd`, `geomloss`, `submitit`, `gradio`, `tensorboard`, `matplotlib`, `scikit-learn`, `scikit-image`。
6. **絶対に入れない**: `triton`（Windows 不可）、`share`（無関係パッケージ）、`opencv_contrib_python` と `opencv_python_headless` の同居。

### 5.3 環境分離の選択肢比較

| 方法 | 利点 | 欠点 |
|---|---|---|
| **Conda env** (`conda create -n tfidg python=3.8.5`) | Python バージョンを綺麗に固定。`environment.yaml` を流用可能。 | Conda が未導入なら追加インストールが必要。 |
| **venv** (`py -3.8 -m venv .venv`) | 軽量・追加ツール不要。 | 3.8.5 を Windows に入れていない場合 `python.org` から個別 DL 必要。 |
| **WSL2 Ubuntu** | Linux 想定の `bash` スクリプトと triton/xformers がそのまま動く。 | Windows GPU 経由は WSL2 のセットアップが必要。 |

> **推奨**: まずは **Conda 環境**で進める（依存ピン留めが厳しいため）。それで詰まったら WSL2 に逃がす。

### 5.4 Python 3.8.5 入手

- `pyenv-win` または公式 `python.org` から 3.8.10 程度を入手（3.8.5 は配布終了済み。3.8 系最終 Windows ビルドで代替）。Conda なら `python=3.8` 指定で十分。

---

## 6. Execution Commands

### 6.1 推論

PowerShell 想定:

```powershell
# CWD は必ず TF-IDG/
cd "C:\Users\seong\OneDrive - Tomomi Research Inc\AI_Development\489.Synthetic_Data\03.TF-IDG\TF-IDG"

# GPU を 1 枚に絞る
$env:CUDA_VISIBLE_DEVICES = "0"

# run_inference.py L341 を編集して dataset_path を MVTec ルートに変更してから:
python run_inference.py
```

> `run.sh` は Bash 専用。PowerShell では使わない。

### 6.2 ダウンストリーム学習

```powershell
python anomaly_detection/train-localization.py `
  --generated_data_path .\Result\MVTec_few `
  --mvtec_path D:\datasets\mvtec_anomaly_detection `
  --save_path .\anomaly_detection\checkpoints\mvtec\localization `
  --epochs 200 --numbers 500 --sample_name all
```

### 6.3 評価

```powershell
python anomaly_detection/test-localization.py `
  --mvtec_path D:\datasets\mvtec_anomaly_detection `
  --checkpoint_path .\anomaly_detection\checkpoints\mvtec\localization `
  --sample_name all
```

> **TODO**: `test-localization.py:173` は `--dataset_path` を required で要求するが、`test()` には `mvtec_path` を渡している（`args.mvtec_path` が未定義）。**コード側の不整合**。後述リスク参照。

---

## 7. Risk Analysis

### 7.1 古いライブラリ互換性

- `transformers==4.19.2` は CUDA 12 / 新 tokenizers / 新 huggingface_hub と衝突しやすい。指定版を厳守する以外に手段なし。
- `pytorch_lightning==1.5.0` は Python 3.10+ で警告多数。3.8 系で固める前提。
- `numpy==1.23.1` 固定。新 numpy（>=2.0）と完全非互換。
- `albumentations==1.3.0` は内部で `qudida` を要求。同伴インストールに任せる。

### 7.2 パス指定 (Windows 特有)

- `run_inference.py:357-358`:
  ```python
  ref_image_name.replace("/test/", "/ground_truth/")
  ```
  → Windows の `glob` 結果は `\\test\\` を含む可能性。**置換に失敗してマスクが見つからない**おそれあり。実装側で `os.sep` を正規化するか、`pathlib` ベースに直す必要が出る。**最小修正候補の最有力**。
- `dataset_path = "/your/dataset/path"` のハードコード。
- `configs/anydoor.yaml:83` の DINOv2 重みパスもハードコード（相対パス `./checkpoint/...`）。CWD 依存。
- `ldm/modules/encoders/modules.py:275` の `OmegaConf.load('./configs/anydoor.yaml')` も CWD 依存。**スクリプトを別ディレクトリから呼ぶと NoSuchFile**。
- `atten/shareatten.py:17` `feature_maps_path = f"./visualization/feature_maps/qkvs"` … 該当ディレクトリ未作成。可視化呼び出しが走ると失敗する可能性。

### 7.3 CUDA / PyTorch バージョン

- `xformers==0.0.18` は CUDA 11.7 / torch 2.0.0 限定の古い wheel。**Windows wheel が無いことが多い**。CUDA 11.8 + torch 2.0.1 に上げるなら xformers は 0.0.22 系を選ぶ必要。
- `triton==2.0.0` は Windows 不可（公式 wheel なし）。
- `nvidia-*-cu11` 系は torch wheel 内部依存。明示インストール不要。

### 7.4 データセット形式

- MVTec AD ライセンスはメール登録制。CI などでの自動取得不可。
- `seg_mask_random_placement_region` がランダム配置を行うため、**マスクが対象画像のフォアグラウンドに被らないと例外**になることあり。MVTec の `transistor` のように形状制御を要する category は別ロジック（`rotate_image_and_mask_for_transistor`）が必要だが現状コメントアウト。
- `MVTec_Anomaly_Detection` データローダ仕様未確認 → **TODO** に記載。

### 7.5 Windows 特有

- `bash` スクリプト（`run.sh`, `shell/*.sh`）は git-bash でも `nvidia-smi` のパスが通っていれば動くが、PowerShell では動かない。
- `os.path.join` と `glob` を併用しているので大半は動くが、**文字列置換のパス操作箇所**（前項）はリスク。
- DLL の OpenCV 衝突（既述）。
- `cv2.setNumThreads(0)` の挙動が一部の OpenCV ビルドで不安定。

### 7.6 論文実装にありがちなハードコード

- `run_inference.py:341` `dataset_path` ハードコード
- `configs/anydoor.yaml:83` DINOv2 パス
- `iseg` モデルパスは `./iseg/coarse_mask_refine.pth` 固定（同梱なので OK）
- `anomaly_detection/train-localization.py:203` `args.dataset_path` を参照しているが `argparse` には `--dataset_path` が無い（`--generated_data_path` のみ）。**Bug**。さらに `picked_classes` 変数は `sample_name=='all'` 経路では未定義。**Bug**。
- `anomaly_detection/test-localization.py:173-183` は `--dataset_path` を required で受けるが、`test()` には `mvtec_path` を渡している。**`args.mvtec_path` 未定義**で AttributeError。
- `predict.py` は AnyDoor 用で TF-IDG とは無関係。誤って実行しないこと。
- `share==1.0.4` は依存に入っているが import されていない（コード grep で参照ゼロ）。
- `regiter_attention_editor_ldm` のタイポは API として確定（呼び出し側もタイポを使用）。直す場合は呼び出し側もすべて差し替え必須。

---

## 8. Step-by-Step Plan

### Step 1: 環境確認（コード未変更・ライブラリ未導入）

- [ ] 現在の Python・PyTorch の状況を確認（`python --version`, `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"`）
- [ ] NVIDIA ドライバ確認: `nvidia-smi`（CUDA 11.7 以上対応のドライバが入っていれば OK）
- [ ] 利用可能な GPU と VRAM を把握
- [ ] Conda（あるいは Miniforge）の有無を確認
- [ ] AnyDoor / DINOv2 重みの DL 経路確認（HuggingFace アカウントの準備）
- [ ] MVTec AD データセットの保存場所・展開状況を確認

### Step 2: 仮想環境作成（既存環境を壊さない）

- [ ] Conda 推奨:
  ```
  conda create -n tfidg python=3.8 -y
  conda activate tfidg
  ```
- [ ] それ以外: `py -3.8 -m venv .venv-tfidg` → `.\.venv-tfidg\Scripts\Activate.ps1`
- [ ] **既存 base/global 環境には絶対 install しない**

### Step 3: 依存関係インストール方針の決定（本書 5.2 に従う）

- [ ] PyTorch を **先に** 単独で導入し動作確認 (`torch.cuda.is_available()`)
- [ ] その後、TF-IDG 必須ライブラリを最小セットで導入
- [ ] xformers は **後回し**（必要になってから）
- [ ] `requirements.txt` は **そのまま使わない**。本書 5.2 のリストを使う
- [ ] 失敗パッケージは個別対応（pyemd / geomloss / triton / share）

### Step 4: 最小サンプル実行（重みなし通電チェック）

- [ ] `python -c "from omegaconf import OmegaConf; print(OmegaConf.load('configs/anydoor.yaml'))"` … YAML が読めるか
- [ ] `python -c "import torch, einops, albumentations, omegaconf, pytorch_lightning, transformers, open_clip"` … import 通るか
- [ ] `python -c "from cldm.model import create_model; create_model('configs/anydoor.yaml')"` … モデル組み立てが通るか（重みロード前）
  - ※ ここで DINOv2 重みパスが見つからずエラーになる可能性があるので、まず `./checkpoint/dinov2_vitg14_pretrain.pth` を配置してから実行する

### Step 5: 推論テスト

- [ ] `./checkpoint/` を作成し AnyDoor / DINOv2 重みを配置
- [ ] `run_inference.py:341` の `dataset_path` を MVTec ルートに変更（コードを **必要最小限のみ**修正）
- [ ] **Windows パス置換 Bug** 対策の暫定対応（`/` 区切りで glob する or `replace(os.sep, "/")` を挟む等）
- [ ] 1 カテゴリだけ走らせて動作確認（例: `bottle/test/broken_large` の 1 枚）
- [ ] `./Result/MVTec_few/...` に出力を確認
- [ ] VRAM 不足なら `configs/inference.yaml` の `save_memory: True` を試す（xformers が必要になる場合あり）

### Step 6: 学習または評価の再現

- [ ] `train-localization.py` の **既知 Bug**（`args.dataset_path` 未定義 / `picked_classes` 未定義）を最小修正
- [ ] `test-localization.py` の `args.mvtec_path` 未定義 Bug を最小修正
- [ ] 1 カテゴリ・少エポックで疎通確認 → 全カテゴリへ拡大
- [ ] `result.csv` が生成されることを確認

### Step 7: 自分のライブラリへ組み込むための整理

- [ ] **CWD 依存**を解消（`ldm/modules/encoders/modules.py` の `OmegaConf.load('./configs/anydoor.yaml')` をモジュール化、もしくは config をパッケージ内リソース化）
- [ ] **ハードコードパス**を引数化（`dataset_path`, DINOv2 重み）
- [ ] **Windows パス置換 Bug** を恒久対応（`pathlib` ベースに移行）
- [ ] `run_inference.py` の `__main__` を関数 API に切り出し、外部から呼び出せるよう整理
- [ ] 自前環境でのライセンス確認（AnyDoor / DINOv2 / MVTec）
- [ ] 本書を `01.reports/` 側にも進捗付きでミラーするか検討

---

## 9. TODO / Questions

実行を経て解決した項目と、なお未解決の項目を分けて記載する。

### 解決済み

- [x] **GPU 仕様** → NVIDIA GeForce RTX 3060 Laptop GPU、**6.44 GB VRAM**（実測 5.3 GiB free）。論文設定 24GB を大幅に下回るため B-revised で対応。
- [x] **NVIDIA ドライバ / CUDA Toolkit** → ドライバ 595.97、CUDA 13.2 capable。torch wheel 同梱の CUDA 11.8 で動作確認。
- [x] **既存 Python 環境** → Anaconda 24.11.0 が `~/anaconda3` に既存。隔離環境 `tfidg` を新規作成（既存環境への影響なし）。
- [x] **MVTec AD 取得状況** → `C:\Datasets-rev002\01.MVTEC_Anomaly_Detection` に展開済み。標準構造（bottle, capsule, hazelnut, leather 他全 15 カテゴリ）を確認。
- [x] **HuggingFace / ModelScope アカウント** → AnyDoor は HuggingFace `spaces/xichenhku/AnyDoor` から認証なしで `curl` で DL 可能。**実サイズ 16.8 GB**（pruned 版でない full ckpt）。
- [x] **xformers が必須か** → 6GB VRAM では `save_memory: True` 必須 → sliced attention 必須 → xformers 必須。`xformers==0.0.22.post7+cu118` を導入（torch を 2.0.1 → 2.1.0 に巻き上げ、torchvision も 0.16.0 に追従）。

### 未解決（参考事項として残す）

- [ ] **`transistor` カテゴリ等の特殊扱い**: `rotate_image_and_mask_for_transistor` のコメントアウト戻しが必要かは未検証。本検証では bottle / capsule / hazelnut / leather のみ確認。
- [ ] **`MVTec_Anomaly_Detection` データローダの期待 I/O 構造**: 学習パイプラインを動かす段階で要精読（`unet_utils/data_loader.py`）。
- [ ] **`predict.py` (Cog) を使うか**: 本検証では未使用。Replicate デプロイ予定なし。
- [ ] **学習の最終目標**: 推論パイプラインの動作確認まで完了。下流の U-Net 学習・評価は未着手。
- [ ] **本リポジトリは外側 `03.TF-IDG/` の git に含めず、内側 `TF-IDG/` を独立リポジトリとして扱う方針で良いか**。
- [ ] **`anomaly_detection/train-localization.py` / `test-localization.py` のバグ修正方針**: upstream フィードバック or 内部フォーク要決定（既知バグ 2 件は §7.6 参照）。

---

## 10. Next Action

順番:

1. **ユーザー確認**（本書 §9 の TODO 解消）
   - GPU 型番 / VRAM
   - NVIDIA ドライバの状況
   - 既存 Python 環境（Anaconda 有無 等）
   - MVTec AD ダウンロード状況
   - 推論まで動けば良いのか、学習・評価まで再現したいのか

2. **環境構築の最初の 1 歩**（コード未変更）
   - Conda 環境を作成（`conda create -n tfidg python=3.8`）
   - PyTorch 2.0.x + CUDA 11.8 wheel のみ導入し、`torch.cuda.is_available()` を確認

3. **重み配置**
   - `TF-IDG/checkpoint/` を作成し DINOv2 と AnyDoor を配置
   - **重みのダウンロードは時間が掛かるので早めに開始**

4. **依存ライブラリ最小セット導入**（本書 §5.2）

5. **疎通テスト**（本書 §8 Step 4）→ **推論 1 枚テスト**（Step 5）

6. その後にコード修正（Windows パス置換、ハードコード削除、Bug 修正）に着手。**この段階までは原則コード未変更**で進める。

> **本書はあくまで実行前の調査・計画フェーズ**。実際のインストールやコード変更は、ユーザーの確認 (§9 の TODO の回答) を得てから着手する。

---

## 11. Execution Results (post-hoc, 2026-05-02 〜 05-03)

### 11.1 動作した最終構成

| 項目 | 値 |
|---|---|
| 仮想環境 | Conda env `tfidg` @ `~/anaconda3/envs/tfidg` (Python 3.8.20) |
| PyTorch | **2.1.0+cu118** (`torch==2.0.1` で開始 → xformers 導入時に巻き上がった) |
| torchvision | **0.16.0+cu118** (torch 2.1.0 に合わせて追従更新) |
| xformers | **0.0.22.post7+cu118** (PyPI には wheel なし、PyTorch 専用 index から取得) |
| その他 | pytorch_lightning 1.5.0 / transformers 4.19.2 / open_clip_torch 2.17.1 / albumentations 1.3.0 / opencv-python 4.7.0.72 / kornia 0.7.3 / geomloss 0.2.6 など |
| 解像度 | **512×512** (256×256 では合成画像 ≈ clean target になり欠陥が出ない) |
| DDIM step | **25** (50 だとサンプラーが ~150s/step に発散して実用外) |
| `start_step` | `ddim_steps // 2 = 12` (元: 25 を比例で半減) |
| `save_memory` | **True** (`low_vram_shift` で submodule shuttling) |
| 1 画像あたり | **~9-12 分** (model load 込み、Sampling 単独 ~7-9 分) |
| VRAM 使用 | 5.4-5.7 GiB（残 300-600 MiB、ぎりぎり） |

### 11.2 適用したコード修正（5 箇所、すべて `run_inference.py` と `configs/inference.yaml`）

1. **`configs/inference.yaml`** — `save_memory: False → True`
2. **`run_inference.py` L21-30 (config 読込部)** — `save_memory` をハードコード `False` から YAML 読込に変更。同時に `use_interactive_seg = config.config_file` という明らかな bug（YAML パスが代入されていた）も修正して `config.use_interactive_seg` に。`TFIDG_RES`, `TFIDG_DDIM_STEPS` 環境変数で解像度・step を上書き可能に。
3. **`run_inference.py` L32-43 (model 配置部)** — `set_per_process_memory_fraction(0.6)` 削除、`model = model.cuda()` を撤去。代わりに `model.low_vram_shift(is_diffusing=False)` で encoding 用配置にし、さらに **親レベル buffers (`betas`, `alphas_cumprod` 等) を手動で GPU 移動**する追加ループを挿入。これがないと `ddim_inversion` の `device = self.model.betas.device` が CPU を返し、デバイス不一致で落ちる。
4. **`run_inference.py` `process_pairs` / `inference_single_image` 内** — ハードコードされた 7 箇所の `512` を `_RES` に、`ddim_steps = 50` を `_DDIM_STEPS` に置換。
5. **`run_inference.py` `__main__`** — `dataset_path = "/your/dataset/path"` 撤去 → argparse 化（`--dataset_path`, `--category`, `--defect_class`, `--num_iterations`, `--save_root`）。**Windows パス置換 bug 対応** で `os.sep → "/"` 正規化を `replace("/test/", "/ground_truth/")` の前に挿入。

### 11.3 検証済みカテゴリ

512×512 / DDIM 25 step で全 4 ケース成功（`Result/MVTec_few/` に出力 PNG・mask・source composite 3 種が生成）:

| Category / Defect | Sampling 時間 | 観察された定性結果 |
|---|---|---|
| bottle / broken_large | 8:18 | 左上マスク領域に金属光沢のチップ状欠陥 |
| capsule / crack | 8:49 | 右端マスク領域に subtle な凹み |
| hazelnut / hole | 7:09 | 下部マスク位置に明確な暗い穴（最も明瞭） |
| leather / cut | 8:41 | 中央マスク領域に細い切り傷ライン |

連続 3 ケース (capsule + hazelnut + leather) のフロント・トゥ・エンド時間は **~46 分**（model リロード × 3 を含む）。

### 11.4 ハマりどころと教訓

1. **`xformers` のインストールで torch が暗黙アップグレードされる** — `xformers==0.0.22.post7+cu118` は torch==2.1.0 を要求し、`torch 2.0.1` を上書きで巻き上げる。torchvision も追従更新が必要 (0.15.2 → 0.16.0)。**結果として「torch 2.0.1 厳守」は崩れた**が動作には支障なし。
2. **AnyDoor checkpoint は 16.8 GB** (README 記載なし) — pruned 版とは別物。実時間で 1〜2 時間の DL 待ちが発生。回線次第では事前 DL を必須に。
3. **`low_vram_shift` は submodule のみ移動し、parent buffer (`betas` 等) は CPU に残る** — 当該 buffer に依存する `ddim_hacked.ddim_inversion` がデバイス不一致で落ちる原因。run_inference.py 側で手動移動が必要。
4. **解像度 512 → 256 への縮小は欠陥転写を破壊** — 数学的には動くが、合成結果が clean target と区別できず使い物にならない。**512 維持は必須**で、step 数のみ削るのが正解。
5. **DDIM 50 step では VRAM thrashing で発散** — 1 step あたり時間が増加し続け（27s → 150s+）、完走見込み 2 時間以上に。**25 step が現実的な上限**。
6. **ViT-G → ViT-L 置換 (元 §10 §B 案) は実質再学習が必要** — projector 形状不一致 (`Linear(1536,1024)` ↔ ViT-L 出力 1024) と feature 分布不一致の二重問題で、AnyDoor checkpoint と整合不能。drop-in 置換不可。
7. **既存環境への影響ゼロを徹底** — すべて `tfidg` env に閉じ込め、`requirements.txt` をそのまま `pip install -r` せず最小セット手動導入。`triton`、`share`、`submitit`、`opencv-contrib-python` などは導入しないことで依存衝突を回避。

### 11.5 残課題 / 次にやれること

- [ ] **モデルロード共通化** — 連続実行時のモデル再ロード（~30 秒 × N）を 1 回に統合するバッチランナを書けば、N=10 で 5 分節約。
- [ ] **解像度・step の CLI 引数化** — 現在は環境変数のみ。`--res` / `--ddim_steps` を argparse に追加すべき。
- [ ] **`transistor` の特殊扱い** — `rotate_image_and_mask_for_transistor` を有効化した場合の挙動を確認していない。
- [ ] **下流タスク (`anomaly_detection/`)** — 学習側の **既知バグ 2 件** (`train-localization.py:203` `args.dataset_path` 未定義 / `picked_classes` 未定義、`test-localization.py:173-183` `args.mvtec_path` 未定義) の修正と、生成欠陥データでの U-Net 学習・評価は未着手。
- [ ] **論文同等の品質再現** — 6GB GPU では DDIM 25 step に削減せざるを得ず、論文ベンチ (50 step) と数値比較する場合は cloud GPU が必要。
- [ ] **CWD 依存の解消** — `ldm/modules/encoders/modules.py` トップレベルの `OmegaConf.load('./configs/anydoor.yaml')` がカレントディレクトリ依存。ライブラリ化時に必須改修。
- [ ] **本書の英訳 / 上流リポジトリへの貢献提案** — 同様の 6-8GB GPU で動かしたい後発者のため。

### 11.6 重要なログ・成果物

- 実行ログ（参考）: `TF-IDG/_run4.log` (run #5, 512+25, 成功)、`TF-IDG/_run_multi.log` (3 カテゴリ連続実行)
- 出力サンプル: `TF-IDG/Result/MVTec_few/{bottle,capsule,hazelnut,leather}/{test,ground_truth,source}/{defect_class}/`
- 重み: `TF-IDG/checkpoint/dinov2_vitg14_pretrain.pth` (4.55 GB), `TF-IDG/checkpoint/epoch=1-step=8687.ckpt` (16.84 GB)
- env: `~/anaconda3/envs/tfidg/`
