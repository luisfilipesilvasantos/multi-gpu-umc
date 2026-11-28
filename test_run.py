#!/usr/bin/env python
import sys
sys.path.insert(0, '.')
try:
    import ast
    with open('src/umc_placement.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print('SYNTAX OK - file parses successfully')
except SyntaxError as e:
    print(f'SYNTAX ERROR at line {e.lineno}: {e.msg}')
    print(f'  Text: {e.text}')
    sys.exit(1)
except Exception as e:
    print(f'ERROR: {type(e).__name__}: {e}')
    sys.exit(1)