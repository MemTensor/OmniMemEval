"""Install the tested Codex binary from the publisher's pinned Linux npm artifact."""

import tempfile
import tarfile
import sys
import shutil
from pathlib import Path
from urllib.request import urlopen
from settings import ROOT, sha

URL = "https://registry.npmjs.org/@openai/codex/-/codex-0.154.0-linux-x64.tgz"
EXPECTED = "3188814c35471432d4123203e0eb38e5bddc60226e3d7ddf0e59e649ea140022"


def install():
    folder = ROOT / "bin"
    folder.mkdir(exist_ok=True)
    target = folder / "codex"
    if target.exists():
        if sha(target) != EXPECTED:
            raise SystemExit("bin/codex 已存在且摘要不符，未覆盖。")
        target.chmod(0o755)
        return
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        tmp = Path(temp)
        package = tmp / "package.tgz"
        if len(sys.argv) > 1:
            package = Path(sys.argv[1])
        else:
            with urlopen(URL, timeout=180) as src, package.open("wb") as out:
                shutil.copyfileobj(src, out)
        name = tmp / "codex"
        with tarfile.open(package, "r:gz") as f:
            item = f.getmember("package/vendor/x86_64-unknown-linux-musl/bin/codex")
            if not item.isfile() or item.size > 450000000:
                raise ValueError("unexpected binary")
            with f.extractfile(item) as src, name.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        print("Codex SHA-256", sha(name))
        if sha(name) != EXPECTED:
            raise ValueError("Codex SHA-256 校验失败")
        name.chmod(0o755)
        name.replace(target)


if __name__ == "__main__":
    install()
