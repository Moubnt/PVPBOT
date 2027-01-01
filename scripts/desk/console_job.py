"""Hidden Windows worker. Each submitted plan may be started once."""

import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pvpbot2 import desk_control as c

if __name__ == "__main__":
    key = sys.argv[1]
    if not re.fullmatch("[a-f0-9]{32}", key):
        raise ValueError("无效任务标识")
    folder = c.HOME / key
    (folder / "started").touch(exist_ok=False)
    try:
        req = c.d.read(folder / "request.json")
        if req["key"] != key:
            raise ValueError("任务不匹配")
        c.request(
            req["mode"],
            req["options"]["rounds"],
            req["minutes"],
            req["options"],
            choice=req["choice"],
            cold=req["cold"],
        )
        c.execute(req)
    except Exception as exc:
        c.d.save(folder / "failure.json", dict(error=str(exc)))
        traceback.print_exc()
        sys.exit(1)
