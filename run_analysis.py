"""Run all code cells from the notebook sequentially to verify correctness."""
import matplotlib
matplotlib.use('Agg')
import json
import sys

with open('IPL_Analysis.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

code_cells = [c['source'] for c in nb['cells'] if c['cell_type'] == 'code']

namespace = {}
for i, src in enumerate(code_cells):
    print(f"\n{'='*60}")
    print(f"Running code cell {i+1}/{len(code_cells)}...")
    print(f"{'='*60}")
    try:
        exec(src, namespace)
        print(f"  Cell {i+1} OK")
    except Exception as e:
        print(f"  ERROR in cell {i+1}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print(f"\n{'='*60}")
print("ALL CELLS EXECUTED SUCCESSFULLY")
print(f"{'='*60}")
