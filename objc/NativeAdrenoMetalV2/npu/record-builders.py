# SPDX-License-Identifier: MIT
"""Generate typed recorder hooks from the public MPSGraph builder declarations in this SDK."""
import pathlib
import re
import sys

methods = {}
for path in sorted(pathlib.Path(sys.argv[1]).glob('MPSGraph*.h')):
    source = re.sub(r'//[^\n]*|/\*.*?\*/', '', path.read_text(), flags=re.S)
    for category in re.findall(r'@interface\s+MPSGraph\s*\([^)]*\)(.*?)@end', source, re.S):
        for ret, decl in re.findall(r'-\s*\(([^)]*)\)\s*([^;]+);', category):
            if not re.match(r'(MPSGraphTensor\s*\*|MPSGraphOperation\s*\*|NSArray\s*<\s*MPSGraphTensor)', ret):
                continue
            decl = re.split(r'MPS_(?:SWIFT|AVAILABLE|DEPRECATED)', decl)[0]
            args = re.findall(r'(\w+)\s*:\s*\(([^)]*)\)', decl)
            if not args or len(args) != decl.count(':'):
                continue
            types = []
            for key, arg in args:
                arg = re.sub(r'_Nullable|_Nonnull|\bnullable\b|\bnonnull\b', '', arg).strip()
                types.append('id' if '*' in arg or 'Block' in arg else arg)
            sel = ''.join(k + ':' for k, _ in args)
            methods[sel] = ', '.join(types)
for name, types in sorted(methods.items()):
    print(f'builder<{types}>("{name}");')
