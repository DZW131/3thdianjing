"""Create a private portable research bundle; never upload this data bundle to GitHub."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

from prepare_sarcomere_sequence_benchmark import verify_frozen_case, SNAPSHOT_NAMES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', type=Path, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Use a new archive path')
    manifest = json.loads((args.prepared/'manifest.json').read_text())
    if not manifest.get('complete'):
        p.error('A complete preparation is required')
    root = Path(__file__).resolve().parents[1]
    sources, pending = set(), ['benchmark_sarcomere_sequences', 'export_sarcomere_edge_review',
                              'audit_sarcomere_known_z', 'pilot_myofibril_sam_prompts']
    while pending:
        module = pending.pop()
        path = root/'tools'/f'{module}.py'
        if path in sources or not path.is_file():
            continue
        sources.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8-sig'))):
            names = ([node.module.split('.')[0]] if isinstance(node, ast.ImportFrom) and node.module
                     else [a.name.split('.')[0] for a in node.names] if isinstance(node, ast.Import) else [])
            pending.extend(name for name in names if (root/'tools'/f'{name}.py').is_file())
    files = [(path, str(path.relative_to(root)).replace('\\', '/')) for path in sorted(sources)]
    for name in ['test_sarcomere_sequence_optimizer.py', 'test_sarcasm_research_adapter.py',
                 'test_sarcomere_region_routes.py', 'test_myofibril_sam_prompts.py',
                 'test_sarcomere_known_z.py', 'test_z_continuations.py', 'test_bundle_z_geodesics.py',
                 'test_boundary_contacts.py', 'test_sarcomere_frozen_inputs.py']:
        files.append((root/'tools'/name, f'tools/{name}'))
    files.extend((root/name, name) for name in ['requirements-sarcomere-graph.txt',
        'docs/SARCOMERE_EXECUTION_20261123.md', 'docs/SARCOMERE_RESEARCH_README.md',
        'docs/SARCOMERE_PROGRESS_20261123.md'])
    files.append((args.prepared/'manifest.json', 'prepared/manifest.json'))
    for spec in manifest['cases']:
        verify_frozen_case(args.prepared/spec['case'], spec)
        files.extend((args.prepared/spec['case']/name, f"prepared/{spec['case']}/{name}") for name in SNAPSHOT_NAMES)
    for name in ['myofibril_analysis.py', 'LICENSE']:
        files.append((args.assets/name, f'upstream/{name}'))
    names = [name for _, name in files]
    if len(names) != len(set(names)):
        raise RuntimeError('Duplicate archive member')
    ledger = dict(contains_private_TEM_images=True, do_not_publish=True,
        upstream_license='Academic/non-commercial SarcAsM; inspect upstream/LICENSE',
        sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for path, name in files})
    with zipfile.ZipFile(args.output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in files:
            archive.write(path, name)
        archive.writestr('bundle_manifest.json', json.dumps(ledger, indent=2))
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError('Archive CRC check failed')
    print(json.dumps(dict(archive=str(args.output), bytes=args.output.stat().st_size,
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(), members=len(files)+1)))


if __name__ == '__main__':
    main()
