#!/bin/bash
# 仓库环境（click / jinja）：一个基础镜像 + 两个干净的基线仓库。约 3 GB，十分钟左右。
#   bash environments/setup_repos.sh
# 结果：镜像 teamstatebench:1；environments/repos/click、environments/repos/jinja（工作树停在基线提交，没有标签和远端）。
set -euo pipefail
cd "$(dirname "$0")"
docker build ${DOCKER_BUILD_ARGS:-} -t "${TSB_IMAGE:-teamstatebench:1}" image   # 构建时连不上外网可以设 DOCKER_BUILD_ARGS="--network host"
mkdir -p repos
clone() {  # 名字 仓库地址 基线提交 分支名
  if [ -f "repos/$1/.git/tsb_ready" ]; then echo "$1 ok"; return; fi
  rm -rf "repos/$1"
  git clone -q "$2" "repos/$1"
  git -C "repos/$1" checkout -q -B "$4" "$3"
  git -C "repos/$1" for-each-ref --format='%(refname)' refs/tags refs/remotes | xargs -r -n1 git -C "repos/$1" update-ref -d
  git -C "repos/$1" for-each-ref --format='%(refname:short)' refs/heads | { grep -vx "$4" || true; } | xargs -r -n1 git -C "repos/$1" branch -q -D
  git -C "repos/$1" remote remove origin
  git -C "repos/$1" reflog expire --expire=now --all && git -C "repos/$1" gc -q --prune=now
  [ "$(git -C repos/$1 rev-parse HEAD)" = "$3" ] && [ -z "$(git -C repos/$1 status --porcelain)" ] || { echo "$1: not at $3" >&2; exit 1; }
  touch "repos/$1/.git/tsb_ready"
  echo "$1 at $(git -C repos/$1 rev-parse --short HEAD)"
}
clone click https://github.com/pallets/click.git d8763b93021c416549b5f8b4b5497234619410db work
clone jinja https://github.com/pallets/jinja.git 896a62135bcc151f2997e028c5125bec2cb2431f main
echo "Repository environment ready."
