# ジグソーパズルを作って、人と同じ手順で解く

好きな画像からジグソーパズルを作り、完成図を見ながら、人と同じ手順のプログラムで解きます。ブラウザの画面で、ピースを置いてみる、回す、机に戻す、という 1 手ごとの動きを見られます。

- パズルを作る: 画像に切れ目を入れ、辺ごとに凸を付け、バラして机に並べる
- パズルを解く: ピースを調べ、完成図に色が近いピースから順に置いてみて、形が合うかを確かめる。行き詰まったら隣を外し、最後に全体を見直す
- どこから手を付けるか、最後の確認、振り返りの 3 か所に、LLM（Amazon Bedrock の Claude Opus 4.8）を使用

## 構成

| ファイル | 内容 |
|---|---|
| simulator/generate.py | パズルを作る（作る 1 切れ目を入れる / 作る 2 凸を付ける / 作る 3 バラして机に並べる） |
| simulator/score.py | 採点（正解と解答を比べる） |
| simulator/app.py | ブラウザの画面 |
| solver/extract.py | 準備（解く 1 机とピースを分ける / 解く 2 角と辺を調べる） |
| solver/edges.py | 辺どうしが合うかの点数（解く 5 置いて確かめる） |
| solver/solve.py | 並べる（解く 4 候補を選ぶ / 解く 5 置いて確かめる / 解く 6 行き詰まったら、隣を外す / 解く 7 最後に見直す） |
| solver/llm.py | LLM を呼ぶ（解く 3 作戦を立てる / 解く 8 確かめて、振り返る） |
| images/ | テスト用の画像 6 枚（作者が Midjourney で作成） |

## 必要なもの

- Python 3.10 以上（動作を確認したのは 3.10.13、macOS）
- Amazon Bedrock で Claude Opus 4.8 を呼べる AWS の認証情報（必要な権限は `bedrock-mantle:CreateInference`）

## 手順

```bash
git clone https://github.com/furuya02/jigsaw-puzzle-make-and-solve.git
cd jigsaw-puzzle-make-and-solve
pip install numpy opencv-python "anthropic[bedrock]"
```

AWS の認証情報が有効なコンソールで、画面のサーバーを起動します。ブラウザが自動で開きます。

```bash
python3 simulator/app.py
```

| 環境変数 | 内容 | 既定 |
|---|---|---|
| AWS_REGION | Amazon Bedrock のリージョン | AWS_DEFAULT_REGION、無ければ ap-northeast-1 |
| JIGSAW_LLM_MODEL | 使うモデル | anthropic.claude-opus-4-8 |

## 動作確認

1. 画面の上の枠に、好きな画像をドロップする（ドロップしない場合は images/kurosiba_001.png を使う）
2. ピース数（28、112、252）を選んで「パズルを作る」を押す
3. 「解く」を押す

左にバラしたピース、右に組み上がっていく絵、右下に処理の記録が表示されます。終わると「112 / 112 ピース完成」のように結果が出ます。

「解く」を押すたびに、Amazon Bedrock を 3 回呼びます（作戦、確認、実況）。呼んだ分の利用料がかかります。

### コマンドラインから使う

```bash
python3 simulator/generate.py --image images/kurosiba_001.png --rows 8 --cols 14 --out out/p112
python3 solver/solve.py out/p112/scene.png out/p112/picture.png out/p112/answer.json
```

solve.py は、`--llm` を付けたときだけ Amazon Bedrock を呼びます。付けなければ、プログラムだけで解きます。

## ライセンス

MIT License
