"""Stage paired image/prediction case folders as read-only symlinks."""

import argparse
import csv
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, required=True)
    parser.add_argument('--masks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image-suffix', default='.jpg')
    parser.add_argument('--mask-suffix', default='.png')
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output must be a new or empty directory')
    args.output.mkdir(parents=True, exist_ok=True)

    cases = []
    for mask in sorted(args.masks.glob(f'*{args.mask_suffix}')):
        image = args.images / f'{mask.stem}{args.image_suffix}'
        if not image.is_file():
            continue
        case_dir = args.output / mask.stem
        case_dir.mkdir()
        (case_dir / 'image.jpg').symlink_to(image.resolve())
        (case_dir / 'prediction.png').symlink_to(mask.resolve())
        cases.append((mask.stem, str(image.resolve()), str(mask.resolve())))
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['case', 'image', 'prediction'])
        writer.writerows(cases)
    print(f'paired_cases={len(cases)}')


if __name__ == '__main__':
    main()
