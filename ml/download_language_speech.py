"""Stream a few pinned FLEURS clips per split for the languages beyond the distortion corpus."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path

from .acquire_pilot import archive_subset

CONFIGS = ('mr_in', 'gu_in', 'pa_in', 'kn_in', 'ml_in', 'or_in', 'as_in', 'ur_pk', 'ne_np')
COUNTS = {'train': 40, 'validation': 10, 'test': 20}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args(argv)
    revision = json.loads(Path('data/sources.json').read_text(encoding='utf-8'))['speech']['revision']

    # A stray quote in the Nepali index swallows rows past the default limit; those clips are simply skipped.
    csv.field_size_limit(6 * 1024 ** 2)

    def fetch(job):
        count = COUNTS[job[1]]
        rows, transferred = archive_subset(args.destination, *job, count, revision, cap=64 * 1024 ** 2,
                                           minimum=count // 2)
        print(f'{job[0]}/{job[1]}: {len(rows)} clips, {transferred / 1024 ** 2:.1f} MiB', flush=True)
        return rows, transferred
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(fetch, [(config, split) for config in CONFIGS for split in COUNTS]))
    (args.destination / 'acquisition.json').write_text(json.dumps(
        {'revision': revision, 'license': 'CC-BY-4.0', 'speech': [row for rows, _ in done for row in rows]},
        indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Total {sum(transferred for _, transferred in done) / 1024 ** 2:.0f} MiB')


if __name__ == '__main__':
    main()
