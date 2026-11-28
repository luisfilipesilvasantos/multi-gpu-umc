import ast
try:
    with open('src/umc_placement.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print('SYNTAX OK')
except SyntaxError as e:
    print(f'SYNTAX ERROR at line {e.lineno}: {e.text}')
    import sys
    sys.exit(1)
except Exception as e:
    print(f'ERROR: {e}')
    import sys
    sys.exit(1)