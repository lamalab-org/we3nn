"""Execute fenced Python examples in README and docs, sharing state per page.

Run only on trusted documentation: this script executes its code blocks.
"""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    import torch
    torch.set_num_threads(1)
    pages = [ROOT / 'README.md', *sorted((ROOT / 'docs').glob('*.md'))]
    count = 0
    for path in pages:
        namespace = {'__name__': '__documentation_example__'}
        torch.manual_seed(0)
        blocks = re.findall(r'^```python\s*\n(.*?)^```\s*$', path.read_text(), re.M | re.S)
        for index, code in enumerate(blocks, 1):
            name = f'{path.relative_to(ROOT)}:example-{index}'
            exec(compile(code, name, 'exec'), namespace)
            count += 1
            print(f'PASS {name}', flush=True)
    print(f'Validated {count} Python examples across {len(pages)} pages.')

if __name__ == '__main__':
    main()
