"""Render reviewed SQL templates locally; never connects to BigQuery."""
import argparse
import re
from pathlib import Path

def render(template: bytes, project: str, dataset: str) -> bytes:
    if not re.fullmatch(r'[a-z][a-z0-9-]{4,28}[a-z0-9]', project):
        raise ValueError('Invalid Google Cloud project identifier')
    if not re.fullmatch(r'[A-Za-z0-9_]{1,1024}', dataset):
        raise ValueError('Invalid BigQuery dataset identifier')
    result = template.replace(b'{{RESEARCH_PROJECT}}', project.encode('ascii')).replace(b'{{RESEARCH_DATASET}}', dataset.encode('ascii'))
    if re.search(rb'\{\{[A-Z_]+\}\}', result):
        raise ValueError('Unresolved template placeholder')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('dataset')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for path in sorted((root / 'sql').rglob('*.sql')):
        dest = args.output / path.relative_to(root / 'sql')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as f:
            f.write(render(path.read_bytes(), args.project, args.dataset))
        print(dest)
