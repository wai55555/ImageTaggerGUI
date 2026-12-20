# -*- mode: python ; coding: utf-8 -*-

import ast
import glob
import os
import re
import shutil

_project_root = os.path.abspath(SPECPATH)
_source_dir = os.path.join(_project_root, 'src')

# Ship every model's hand-authored model_config.json (NOT the multi-GB model.onnx files,
# which the app downloads at runtime) plus PixAI's curated tag-translation CSVs, keeping
# the models/<model_id>/ directory structure. constants._seed_bundled_model_files() copies
# them out of _internal/ into the user-visible models/ folder on first launch.
_model_datas = [
    (p, os.path.relpath(os.path.dirname(p), _project_root))
    for p in glob.glob(os.path.join(_project_root, 'models', '*', 'model_config.json'))
]


def _app_constant(name):
    try:
        src = open(os.path.join(_source_dir, 'constants.py'), encoding='utf-8').read()
    except OSError as exc:
        raise SystemExit(
            f'ImageTaggerGUI.spec: cannot read constants.py ({exc!r})') from exc
    m = re.search(r'^' + re.escape(name) + r'\s*=\s*"([^"]+)"', src, re.M)
    if not m or not m.group(1).strip():
        raise SystemExit(
            f'ImageTaggerGUI.spec: constants.py must define a non-empty string {name}')
    return m.group(1)


def _app_name():
    return _app_constant('APP_NAME')


def _version_info_file():
    """Write a PyInstaller version resource using the app's version constants."""
    name = _app_name()
    version = _app_constant('APP_VERSION')
    parts = [int(part) for part in re.findall(r'\d+', version)[:4]]
    parts += [0] * (4 - len(parts))
    company = _app_constant('APP_COMPANY')
    copyright_text = _app_constant('APP_COPYRIGHT')
    path = os.path.join(_project_root, 'build', f'{name}_version_info.txt')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        handle.write(
            "VSVersionInfo(\n"
            "  ffi=FixedFileInfo(\n"
            f"    filevers={tuple(parts)},\n"
            f"    prodvers={tuple(parts)},\n"
            "    mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)\n"
            "  ),\n"
            "  kids=[\n"
            "    StringFileInfo([\n"
            "      StringTable('040904B0', [\n"
            f"        StringStruct('CompanyName', {company!r}),\n"
            f"        StringStruct('FileDescription', {name!r}),\n"
            f"        StringStruct('FileVersion', {version!r}),\n"
            f"        StringStruct('InternalName', {name!r}),\n"
            f"        StringStruct('OriginalFilename', {(name + '.exe')!r}),\n"
            f"        StringStruct('ProductName', {name!r}),\n"
            f"        StringStruct('ProductVersion', {version!r}),\n"
            f"        StringStruct('LegalCopyright', {copyright_text!r})\n"
            "      ])\n"
            "    ]),\n"
            "    VarFileInfo([VarStruct('Translation', [1033, 1200])])\n"
            "  ]\n"
            ")\n"
        )
    return path


def _translation_suffixes():
    """The languages tag_utils actually loads, read straight from the source so a new
    language never silently misses the build. Falls back to the current list."""
    fallback = ["jp", "fr", "de", "es", "ru", "zh_CN", "zh_TW", "ko"]
    try:
        src = open(os.path.join(_source_dir, 'tag_utils.py'), encoding='utf-8').read()
        match = re.search(r'_TRANSLATION_LANGUAGE_SUFFIXES\s*=\s*(\[[^\]]*\])', src)
        return ast.literal_eval(match.group(1)) if match else fallback
    except Exception:
        return fallback


# Only the 8 hand-curated translation CSVs. A bare `selected_tags*.csv` glob would also
# sweep up selected_tags.csv (downloaded at runtime) and selected_tags_en.csv (redundant),
# both gitignored - that would make the build depend on the developer's local downloads.
_pixai_dir = os.path.join(_project_root, 'models', 'pixai-tagger-v0.9')
_model_datas += [
    (os.path.join(_pixai_dir, f'selected_tags_{suffix}.csv'),
     os.path.relpath(_pixai_dir, _project_root))
    for suffix in _translation_suffixes()
    if os.path.isfile(os.path.join(_pixai_dir, f'selected_tags_{suffix}.csv'))
]

# PixAI Tagger v1.0 translation delivery (spec REQ-1.4): an EXPLICIT list, matching the
# v0.9 CSVs. A `config*.json` glob would also sweep up the downloaded config.json and drag
# the build into depending on the developer's local download state (the v0.9 trap).
# config.i18n.delivery-manifest.json is bundled for runtime validation only (D-2).
_pixai_v1_dir = os.path.join(_project_root, 'models', 'pixai-tagger-v1.0')
# Keep the locale list in sync with the loader's single source of truth. A language
# added to tag_utils._TRANSLATION_LANGUAGE_SUFFIXES must not be silently omitted from
# the frozen build's clone set.
_pixai_v1_files = tuple(
    f'config.{suffix}.json' for suffix in _translation_suffixes()
) + (
    'config.i18n.meta.json', 'config.i18n.delivery-manifest.json',
)
# A release must ship the complete delivery: silently dropping a missing file would
# produce a build that falls back to English for part of the feature. Fail here instead.
_missing_pixai_v1 = [
    name for name in _pixai_v1_files
    if not os.path.isfile(os.path.join(_pixai_v1_dir, name))
]
if _missing_pixai_v1:
    raise SystemExit(
        'ImageTaggerGUI.spec: missing PixAI Tagger v1.0 translation file(s): '
        + ', '.join(_missing_pixai_v1)
    )
_model_datas += [
    (os.path.join(_pixai_v1_dir, name), os.path.relpath(_pixai_v1_dir, _project_root))
    for name in _pixai_v1_files
]


# The runtime GPU-component manifest, if a release build has generated it
# (tools/gen_gpu_components.py). Lands at _internal/gpu_components.json, which
# constants.RESOURCE_DIR points at. Absent in dev/source builds -> no GPU prompt.
_gpu_components = os.path.join(_project_root, 'gpu_components.json')
_gpu_datas = [(_gpu_components, '.')] if os.path.isfile(_gpu_components) else []
if _gpu_datas:
    # 存在のみでは種別欠落・版ずれ・空specが素通りする。生成器の検証を再利用し、
    # 契約を満たさないspecはビルドを落とす（配布後にGPUが二度と有効化できない
    # ビルドを成功扱いで出荷しないため）。
    import importlib.util as _ilu
    import json as _json
    import re as _re
    from pathlib import Path

    _gen_path = os.path.join(SPECPATH, 'tools', 'gen_gpu_components.py')
    _gen_spec = _ilu.spec_from_file_location('_gen_gpu_components_gate', _gen_path)
    _gen_mod = _ilu.module_from_spec(_gen_spec)
    _gen_spec.loader.exec_module(_gen_mod)
    _req_txt = Path(_project_root, 'requirements.txt').read_text(encoding='utf-8')
    _m = _re.search(r"^\s*onnxruntime-gpu==([0-9][0-9.]*)\s*$", _req_txt, _re.MULTILINE)
    _pin = _m.group(1) if _m else None
    try:
        _spec_data = _json.loads(Path(_gpu_components).read_text(encoding='utf-8'))
    except Exception as _exc:
        raise SystemExit(f'ImageTaggerGUI.spec: gpu_components.json is not valid JSON ({_exc!r})')
    _problems = _gen_mod.validate_spec(_spec_data, _pin)
    _problems += _gen_mod.validate_installed_onnxruntime(_pin)
    if _problems:
        raise SystemExit(
            'ImageTaggerGUI.spec: gpu_components.json failed validation: '
            + '; '.join(_problems)
            + '. Regenerate with tools/gen_gpu_components.py.')

# The engine now comes from an installed, tag-pinned distribution rather than
# the repository tree. PyInstaller would otherwise only warn about a missing
# module and still produce an executable that cannot import tagger_engine or
# load the captioner extra dependencies.
import importlib.util as _ilu
from pathlib import Path

_gate_path = Path(_project_root, 'tools', 'build_dependency_gate.py')
_gate_spec = _ilu.spec_from_file_location('_build_dependency_gate', _gate_path)
_gate_mod = _ilu.module_from_spec(_gate_spec)
_gate_spec.loader.exec_module(_gate_mod)
try:
    import tagger_engine as _installed_engine
except Exception as _exc:
    raise SystemExit(
        'ImageTaggerGUI.spec: tagger_engine is not installed; '
        f'install requirements.txt before building ({_exc!r})')
try:
    import tokenizers as _installed_tokenizers
except Exception as _exc:
    raise SystemExit(
        'ImageTaggerGUI.spec: tokenizers is not installed; '
        f'install requirements.txt with tagger_engine[gpu,captioner] ({_exc!r})')
try:
    from importlib import metadata as _build_metadata
    _engine_requires = _build_metadata.requires('tagger_engine') or []
    _tokenizers_version = _build_metadata.version('tokenizers')
except Exception as _exc:
    raise SystemExit(
        'ImageTaggerGUI.spec: could not read installed dependency metadata '
        f'({_exc!r})')
_engine_req = Path(_project_root, 'requirements.txt').read_text(encoding='utf-8')
_gate_mod.validate_build_requirements(
    _engine_req,
    engine_version=getattr(_installed_engine, '__version__', None),
    engine_requires=_engine_requires,
    tokenizers_available=callable(
        getattr(getattr(_installed_tokenizers, 'Tokenizer', None), 'from_file', None)),
    tokenizers_version=_tokenizers_version,
)

a = Analysis(
    [os.path.join(_source_dir, 'image_tagger_gui.py')],
    pathex=[_source_dir],
    binaries=[],
    datas=[(os.path.join(_project_root, 'icons'), 'icons'),
           (os.path.join(_project_root, 'lang'), 'lang'),
           ] + _model_datas + _gpu_datas,
    hiddenimports=[
        'PySide6.QtCore', 'PySide6.QtGui', 'PySide6.QtWidgets',
        # keyring はバックエンドを entry point 経由で探すため、凍結ビルドでは
        # 明示しないと 1つも見つからず、API キーが毎回セッション保持に落ちる。
        'keyring.backends.Windows',
        'keyring.backends.SecretService',
        'keyring.backends.kwallet',
        'keyring.backends.chainer',
        'keyring.backends.fail',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PySide6.QtWebEngineCore', 'PySide6.QtMultimedia', 'PySide6.QtCharts', 'PySide6.QtSql', 'PySide6.QtPrintSupport', 'QtWebEngineCore', 'QtSql', 'QtNetwork', 'QtTest', 'tkinter'],
    noarchive=False,
    optimize=0,
)
# onnxruntime-gpu ships onnxruntime_providers_cuda.dll (~200MB+). GPU support is
# opt-in: the app downloads that DLL plus the NVIDIA runtime DLLs at runtime into
# gpu_runtime/ (docs/260910_gpu_acceleration_impl_plan.md). Strip it here so the
# distributed zip stays small; onnxruntime_providers_shared.dll (tiny) is kept.
_stripped_cuda_provider = any(
    os.path.basename(b[0]).lower() == 'onnxruntime_providers_cuda.dll' for b in a.binaries)
a.binaries = [b for b in a.binaries
              if os.path.basename(b[0]).lower() != 'onnxruntime_providers_cuda.dll']
if _stripped_cuda_provider and not _gpu_datas:
    # The strip above and bundling gpu_components.json are two independent steps;
    # forgetting `tools/gen_gpu_components.py` before this build would otherwise
    # silently ship a release where GPU acceleration can never be enabled - a
    # print()-only warning is easy to miss in build output, and a completed build
    # with exit code 0 reads as success (CodeRabbit review, PR #21). Fail the
    # build instead, so a mis-rolled release is caught here, not by a user.
    raise SystemExit(
        'ImageTaggerGUI.spec: onnxruntime_providers_cuda.dll was stripped from '
        'this build but gpu_components.json is missing, which would permanently '
        'disable GPU acceleration in this build. Run tools/gen_gpu_components.py '
        'first, or delete onnxruntime-gpu from this environment if a CPU-only '
        'build is actually what you want.')

# Trim unused Qt payloads from the frozen bundle without changing the installed
# PySide6 package: keep only Japanese/English Qt translations, required platform
# plugins/image formats, and the Qt DLLs used by the app's QtCore/QtGui/QtWidgets
# imports. The app icon is .ico, so the retained imageformats/iconengines cover
# its runtime image needs.
_KEEP_QT_TRANSLATIONS = {
    f"{prefix}_{lang}.qm"
    for prefix in ("qt", "qt_help", "qtbase")
    for lang in ("ja", "en")
}
_QT_EXCLUDED_BINARIES = {
    "opengl32sw.dll",
    "qt6pdf.dll",
    "qt6quick.dll",
    "qt6qml.dll",
    "qt6network.dll",
    "qtnetwork.pyd",
    "qt6qmlmodels.dll",
    "qt6opengl.dll",
    "qt6svg.dll",
}


def _is_excluded_qt_entry(dest_name):
    normalized = str(dest_name).replace("\\", "/")
    parts = normalized.split("/")
    pyside_index = next((i for i, part in enumerate(parts)
                         if part.lower() == "pyside6"), None)
    if pyside_index is None:
        return False
    rest = "/".join(parts[pyside_index + 1:]).lower()
    name = parts[-1].lower()
    if rest.startswith("translations/") and name.endswith(".qm"):
        return name not in _KEEP_QT_TRANSLATIONS
    if rest.startswith("plugins/"):
        plugin_parts = rest.split("/")
        category = plugin_parts[1] if len(plugin_parts) > 2 else ""
        if category == "platforms":
            return name in {"qdirect2d.dll", "qminimal.dll", "qoffscreen.dll"}
        if category in {"tls", "networkinformation", "platforminputcontexts"}:
            return True
        if category == "generic":
            return name == "qtuiotouchplugin.dll"
        if category == "imageformats":
            return name not in {"qjpeg.dll", "qwebp.dll", "qico.dll", "qsvg.dll"}
        return False
    return rest in _QT_EXCLUDED_BINARIES


def _filter_qt_entries(entries):
    return [entry for entry in entries
            if not _is_excluded_qt_entry(entry[0])]


a.binaries = _filter_qt_entries(a.binaries)
a.datas = _filter_qt_entries(a.datas)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=_app_name(),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[os.path.join(_project_root, 'icons', 'app_icon.ico')],
    version=_version_info_file(),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=_app_name(),
)

# PyInstaller places datas under _internal/. Ship the documentation where users
# expect it: next to the executable in the release zip.
_dist_root = os.path.join(DISTPATH, _app_name())
_readme = os.path.join(_project_root, 'readme.md')
if not os.path.isfile(_readme):
    raise SystemExit('ImageTaggerGUI.spec: readme.md is missing from the project root')
shutil.copy2(_readme, os.path.join(_dist_root, 'readme.md'))
_localized_readme = os.path.join(_project_root, 'readme')
if os.path.isdir(_localized_readme):
    shutil.copytree(_localized_readme, os.path.join(_dist_root, 'readme'), dirs_exist_ok=True)
