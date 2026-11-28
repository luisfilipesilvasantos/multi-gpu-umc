import ast
import sys

try:
    with open('src/umc_placement.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print('SYNTAX OK')
except SyntaxError as e:
    print(f'SYNTAX ERROR: {e}')
    sys.exit(1)
except Exception as e:
    print(f'ERROR: {e}')
    sys.exit(1)