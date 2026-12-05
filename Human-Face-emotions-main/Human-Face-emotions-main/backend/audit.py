"""Offline delivery checks: python3 -m backend.audit (no third-party dependencies)."""
import ast
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    sources = list((ROOT/'backend').rglob('*.py')) + [ROOT/'main.py', ROOT/'emotion_recognition_cnn.py']
    for source in sources:
        ast.parse(source.read_text(), filename=str(source))
    print(f'Python syntax: {len(sources)} files passed')
    legacy = ['main.py','emotion_recognition_cnn.py','model.h5','HaarcascadeclassifierCascadeClassifier.xml','requirements.txt']
    for filename in legacy:
        expected = subprocess.check_output(['git','rev-parse',f'HEAD:{filename}'],cwd=ROOT,text=True).strip()
        actual = subprocess.check_output(['git','hash-object',filename],cwd=ROOT,text=True).strip()
        if actual != expected:
            raise AssertionError(f'Legacy file changed: {filename}')
    print(f'Legacy preservation: {len(legacy)} files byte-identical to HEAD')
    ET.parse(ROOT/'HaarcascadeclassifierCascadeClassifier.xml')
    with (ROOT/'model.h5').open('rb') as model:
        assert model.read(8)==b'\x89HDF\r\n\x1a\n'
    print('Assets: cascade XML parses; model has HDF5 signature (inference not tested)')
    examples = re.findall(r'```json\n(.*?)\n```',(ROOT/'BACKEND_README.md').read_text(),re.S)
    for example in examples:
        json.loads(example)
    print(f'Documentation: {len(examples)} JSON examples parse')
    for filename in ['sessions/audit-test/metadata.json','backend/models/audit-test.joblib',
                     'backend/models/audit-test.metadata.json','firmware/esp32_s3_hub/.pio/audit-test']:
        subprocess.run(['git','check-ignore','-q',filename],cwd=ROOT,check=True)
    assert subprocess.run(['git','check-ignore','-q','sessions/.gitkeep'],cwd=ROOT).returncode==1
    print('Runtime exclusions: 4 paths ignored; sessions/.gitkeep retained')

if __name__ == '__main__':
    main()
