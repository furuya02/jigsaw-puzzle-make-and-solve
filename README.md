# Make a jigsaw puzzle and solve it the way a person does

This project turns any image into a jigsaw puzzle and solves it with a program that follows the same steps a person takes while looking at the finished picture. A browser page shows every move: trying a piece, rotating it, and putting it back on the desk.

- Making the puzzle: cut the image along a grid, add a tab or a blank to each edge, then scatter the pieces on a desk
- Solving the puzzle: examine the pieces, try the ones whose colors are closest to the finished picture, and check whether their shapes fit. When stuck, remove a neighbor; at the end, review the whole board
- An LLM (Claude Opus 4.8 on Amazon Bedrock) is used in three places: deciding where to start, the final check, and the commentary

## Layout

| File | Contents |
|---|---|
| simulator/generate.py | Makes the puzzle (cut lines, tabs, scattering the pieces on the desk) |
| simulator/score.py | Scoring (compares the answer with the truth) |
| simulator/app.py | The browser page |
| solver/extract.py | Preparation (separating the pieces from the desk, finding corners and edges) |
| solver/edges.py | Score for how well two edges fit |
| solver/solve.py | Placing the pieces (choosing candidates, trying them, removing a neighbor when stuck, the final review) |
| solver/llm.py | Calls the LLM (the plan, the final check, the commentary) |
| images/ | Six test images (created by the author with Midjourney) |

## Requirements

- Python 3.10 or later (verified with 3.10.13 on macOS)
- AWS credentials that can call Claude Opus 4.8 on Amazon Bedrock (required permission: `bedrock-mantle:CreateInference`)

## Setup

```bash
git clone https://github.com/furuya02/jigsaw-puzzle-make-and-solve.git
cd jigsaw-puzzle-make-and-solve
pip install numpy opencv-python "anthropic[bedrock]"
```

Start the server from a console where your AWS credentials are active. The browser opens automatically.

```bash
python3 simulator/app.py
```

| Environment variable | Meaning | Default |
|---|---|---|
| AWS_REGION | Amazon Bedrock region | AWS_DEFAULT_REGION, or ap-northeast-1 |
| JIGSAW_LLM_MODEL | Model to call | anthropic.claude-opus-4-8 |

## Checking that it works

1. Drop any image onto the box at the top of the page (if you drop nothing, images/kurosiba_001.png is used)
2. Choose the number of pieces (28, 112, or 252) and press the make button
3. Press the solve button

The scattered pieces are shown on the left, the picture being assembled on the right, and a log of each step at the bottom right. When it finishes, the result is shown, for example 112 / 112 pieces.

Each solve calls Amazon Bedrock three times (the plan, the final check, the commentary), and you are charged for those calls.

### From the command line

```bash
python3 simulator/generate.py --image images/kurosiba_001.png --rows 8 --cols 14 --out out/p112
python3 solver/solve.py out/p112/scene.png out/p112/picture.png out/p112/answer.json
```

solve.py calls Amazon Bedrock only when `--llm` is given. Without it, the puzzle is solved by the program alone.

## License

MIT License
