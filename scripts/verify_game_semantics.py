"""Explicit read-only current-host fingerprint check; no input or network."""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pvpbot2.game_semantics import verify_game_semantics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise ValueError('Use a new output file inside this project')
    result = verify_game_semantics(ROOT)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({key: result.get(key) for key in
                     ('enabled', 'verified', 'profile_sha256', 'seconds', 'reason')}))
    if not result.get('verified'):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
