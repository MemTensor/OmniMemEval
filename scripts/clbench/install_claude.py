"""Install the exact tested Linux x64 binary from its publisher's npm package."""

import platform
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

from settings import ROOT, VERSION, sha

EXPECTED = "d8b4eb85b7df544a72d690779048ec5eff60c1475f00cdd4f73d0c473634967b"
URL = f"https://registry.npmjs.org/@anthropic-ai/claude-code-linux-x64/-/claude-code-linux-x64-{VERSION}.tgz"


def install():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise SystemExit("该安装脚本仅支持 Linux x86_64。")
    folder = ROOT / "bin"
    folder.mkdir(exist_ok=True)
    target = folder / "claude"
    if target.exists():
        if sha(target) != EXPECTED:
            raise SystemExit("bin/claude 已存在且校验值不同，请自行核对，未覆盖。")
        target.chmod(0o755)
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        package = Path(tmp) / "package.tgz"
        if len(sys.argv) == 2:
            package = Path(sys.argv[1])
        else:
            print("正在从 npm 获取 Claude Code", VERSION, flush=True)
            with urlopen(URL, timeout=180) as resp, package.open("wb") as out:
                shutil.copyfileobj(resp, out)
        with tarfile.open(package, "r:gz") as arc:
            for name in ("claude", "LICENSE.md"):
                item = arc.getmember("package/" + name)
                if not item.isfile() or item.size > 450000000:
                    raise ValueError("unexpected npm member")
                with arc.extractfile(item) as f, (Path(tmp) / name).open("wb") as out:
                    shutil.copyfileobj(f, out)
        binary = Path(tmp) / "claude"
        if sha(binary) != EXPECTED:
            raise ValueError("SHA-256 校验失败")
        binary.chmod(0o755)
        (Path(tmp) / "LICENSE.md").replace(folder / "CLAUDE-LICENSE.md")
        binary.replace(target)
    print("已安装并校验", target)


if __name__ == "__main__":
    install()
