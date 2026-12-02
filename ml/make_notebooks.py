# Converts each ml/0X_*.py script (cells separated by "# %%") into a Colab-ready .ipynb.
# Run in VS Code terminal from the project root:  python ml/make_notebooks.py
import glob
import json
import os
import re

ML_DIR = os.path.dirname(os.path.abspath(__file__))

for script in sorted(glob.glob(os.path.join(ML_DIR, '0*_*.py'))):
    src = open(script, encoding='utf-8').read()
    header, *cells = re.split(r'^# %% ', src, flags=re.M)
    nb_cells = [{'cell_type': 'markdown', 'metadata': {},
                 'source': ['\n'.join(line.lstrip('# ') for line in header.strip().splitlines())]}]
    for cell in cells:
        title, _, body = cell.partition('\n')
        nb_cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': ['### ' + title.strip()]})
        nb_cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
                         'source': body.strip('\n').splitlines(keepends=True)})
    notebook = {'cells': nb_cells, 'nbformat': 4, 'nbformat_minor': 5,
                'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                             'language_info': {'name': 'python'}, 'accelerator': 'GPU'}}
    out = script[:-3] + '.ipynb'
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=1)
    print('Wrote', os.path.basename(out))
