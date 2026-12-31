#!/bin/bash
# 下载 CL-bench database_exploration 的产品库到 environments/db/。
#   bash environments/setup_db.sh
# 数据库来源：https://huggingface.co/datasets/continual-learning-bench/database-exploration（Apache-2.0）。
# TSB_DB_URL 可指定下载基址。手动下载时可设 TSB_DB_PATH 指向 products.db 所在目录。
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p db
base="${TSB_DB_URL:-https://huggingface.co/datasets/continual-learning-bench/database-exploration/resolve/main}"
out="db/products.db"
if [ -s "$out" ]; then echo "products.db ok"; exit 0; fi
curl -fL --retry 3 -o "$out.part" "${base%/}/products.db"
mv "$out.part" "$out"
echo "DB environment ready: $out"
