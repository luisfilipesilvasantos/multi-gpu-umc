import ast
try:
    with open('src/umc_placement.py', 'r', encoding='utf-8') as f:
        code = f.read()
    ast.parse(code)
    print('SYNTAX OK')
except SyntaxError as e:
    print(f'SYNTAX ERROR at line {e.lineno}: {e.msg}')
    print(f'  Text: {repr(e.text)}')
except Exception as e:
    print(f'ERROR: {type(e).__name__}: {e}')