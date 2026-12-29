"""LLM（Claude）に任せる 3 つの役。solve.py に --llm を付けたときだけ使う。

  解く 3  作戦を立てる        plan       完成図を見て、手を付ける順番を決める
  解く 8  確かめて、振り返る  verify     組み上がった絵と完成図を見比べて、おかしい所が無いかを答える
                              commentary 解いた記録を読んで、どこで苦労したかを文章にする

ピースを 1 枚ずつ合わせる処理（解く 4〜7）は、LLM を呼ばずにプログラムだけで行う。
Amazon Bedrock 経由で呼ぶ。AWS の認証情報が有効なコンソールから起動する（pip install "anthropic[bedrock]" が必要）。
リージョンは環境変数 AWS_REGION（無ければ AWS_DEFAULT_REGION、どちらも無ければ ap-northeast-1）。
"""
import base64
import json
import os

import cv2
from anthropic import AnthropicBedrockMantle

# モデルは環境変数 JIGSAW_LLM_MODEL で変えられる。既定は、Amazon Bedrock で申請なしに使える Claude Opus 4.8
MODEL = os.environ.get("JIGSAW_LLM_MODEL", "anthropic.claude-opus-4-8")
client = AnthropicBedrockMantle(aws_region=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "ap-northeast-1")


def ask(images, prompt, schema):
    """画像（BGR）と質問を送り、schema どおりの JSON を受け取る"""
    content = []
    for im in images:
        f = min(1.0, 1024 / max(im.shape[:2]))  # 長い辺を 1024 画素までに縮めて送る
        jpg = cv2.imencode(".jpg", cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))[1]
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpg).decode()}})
    r = client.messages.create(
        model=MODEL, max_tokens=16000,
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": content + [{"type": "text", "text": prompt}]}])
    if r.stop_reason == "refusal":
        raise RuntimeError("モデルが応答を断りました")
    return json.loads(next(b.text for b in r.content if b.type == "text"))


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR, NUM = {"type": "string"}, {"type": "number"}


def plan(picture, rows, cols):
    """解く 3  作戦を立てる: 手を付ける順番。[{name, reason, area: "frame" | "rect", x0, y0, x1, y1}]（座標は 0〜1）"""
    schema = obj(steps={"type": "array", "items": obj(name=STR, reason=STR, area={"type": "string", "enum": ["frame", "rect"]}, x0=NUM, y0=NUM, x1=NUM, y1=NUM)})
    return ask([picture], f"""この絵は、縦 {rows} × 横 {cols} のジグソーパズルの完成図です。人がこのパズルを解くとき、どこから手を付けるかの作戦を立ててください。

- 3〜6 個の手順に分け、手を付ける順に並べる
- 絵に特徴があって場所の見当を付けやすい部分を先に、空や地面のように似たピースが続く部分を後にする
- 外枠（平らな辺を持つピース）を 1 つの手順にしたいときは area を "frame" にする（そのとき座標は 0 でよい）
- それ以外は area を "rect" にし、絵の中の範囲を x0, y0（左上）と x1, y1（右下）で示す。座標は絵の左上を (0, 0)、右下を (1, 1) とする割合
- 全部の手順を合わせると、絵の全体を覆うようにする
- name は 10 文字以内、reason は 40 文字以内の日本語""", schema)["steps"]


def verify(assembled, picture):
    """解く 8  確かめる: {complete, comment, doubts: [{x, y, reason}]}（座標は 0〜1）"""
    schema = obj(complete={"type": "boolean"}, comment=STR, doubts={"type": "array", "items": obj(x=NUM, y=NUM, reason=STR)})
    return ask([assembled, picture], """1 枚目は、プログラムがジグソーパズルを組み上げた結果です。2 枚目は完成図です。
1 枚目が完成図どおりに組み上がっているかを見比べてください。ピースの境目の線、境目に並ぶ小さな点（机の色）、わずかな色の違いは気にしなくてかまいません。
絵がつながっていない、向きがおかしい、場所が入れ替わっている、と見える所があれば doubts に入れてください（位置は 1 枚目の左上を (0, 0)、右下を (1, 1) とする割合）。無ければ空にします。
comment は 60 文字以内の日本語で、見比べた結果をひとことで書いてください。""", schema)


def commentary(picture, record):
    """解く 8  振り返る: 解いた記録（record）を読んで、どこで苦労したかを 3〜4 文で"""
    schema = obj(text=STR)
    return ask([picture], f"""この絵のジグソーパズルを、プログラムが人と同じ手順（完成図の色で見当を付けて 1 枚取る → 置いてみる → 合わなければ回す → だめなら机に戻す）で解きました。
下の記録を読んで、どこがすんなり進み、どこで苦労したかを、絵の内容と結び付けて 3〜4 文の日本語で解説してください。数字は記録にあるものだけを使ってください。

{json.dumps(record, ensure_ascii=False)}""", schema)["text"]
