"""在项目根目录启动糖尿病风险评估网页。"""

import argparse

from web import app

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=7860)
parser.add_argument("--share", action="store_true", help="生成公网临时链接")
args = parser.parse_args()

app.init()
app.launch(host=args.host, port=args.port, share=args.share)
