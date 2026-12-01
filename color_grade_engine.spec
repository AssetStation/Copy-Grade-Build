# -*- mode: python ; coding: utf-8 -*-
import sys
import os

block_cipher = None

datas = []
binaries = []
hiddenimports = [
    'cv2',
    'numpy',
    'PIL',
    'PIL.Image',
    'PIL.ImageOps',
]

script_path = os.path.abspath('engine/color_grade_engine.py')
if not os.path.exists(script_path):
    script_path = os.path.abspath('color_grade_engine.py')

a = Analysis(
    [script_path],
    pathex=['.', 'engine'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'tkinter',
        'matplotlib',
        'scipy',
        'torch',
        'torchvision',
        'torchaudio',
        'onnxruntime',
        'soundfile',
        'tokenizers',
        'notebook',
        'IPython',
        'PIL._tkinter_finder',
        'pytest',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

output_name = os.environ.get('EXE_NAME', 'color_grade_engine')
target_arch = os.environ.get('TARGET_ARCH', None)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name=output_name,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=target_arch,
    codesign_identity=None,
    entitlements_file=None,
)
