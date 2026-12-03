from pathlib import Path
from urllib.request import urlopen
import hashlib

URL = ('https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/'
       '002_lightweightSR_DIV2K_s64w8_SwinIR-S_x4.pth')
EXPECTED = '09fad24e32ae62722e1a055efde9921328f4137981bab0a42a4a3a806306c58e'
PATH = Path(__file__).resolve().parent / 'pretrained' / 'swinir_s_x4.pth'


def verify(content):
    return hashlib.sha256(content).hexdigest() == EXPECTED


if __name__ == '__main__':
    if not PATH.is_file() or not verify(PATH.read_bytes()):
        PATH.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=60) as source:
            data = source.read()
        if not verify(data):
            raise RuntimeError('Unexpected SwinIR pretrained checkpoint checksum.')
        temporary = PATH.with_suffix('.part')
        temporary.write_bytes(data)
        temporary.replace(PATH)
    print(PATH)
