"""PyInstaller bundle filter for unused Qt payloads."""
from __future__ import annotations

_KEEP_QT_LANGS = ("ja", "en")
KEEP_QT_TRANSLATIONS = frozenset(
    f"{prefix}_{lang}.qm"
    for prefix in ("qt", "qt_help", "qtbase")
    for lang in _KEEP_QT_LANGS
)
ALLOWED_QT_PLUGINS = frozenset({
    "plugins/platforms/qwindows.dll",
    "plugins/styles/qmodernwindowsstyle.dll",
    "plugins/imageformats/qico.dll",
    "plugins/imageformats/qjpeg.dll",
    "plugins/imageformats/qwebp.dll",
})
EXCLUDED_QT_BINARIES = frozenset({
    "opengl32sw.dll",
    "qt6pdf.dll",
    "qt6quick.dll",
    "qt6qml.dll",
    "qt6network.dll",
    "qtnetwork.pyd",
    "qt6qmlmodels.dll",
    "qt6opengl.dll",
    "qt6svg.dll",
})
REQUIRED_QT_ENTRIES = frozenset(
    ALLOWED_QT_PLUGINS
    | {f"translations/{name}" for name in KEEP_QT_TRANSLATIONS}
)


def _pyside6_rest(dest_name) -> str | None:
    normalized = str(dest_name).replace("\\", "/")
    parts = normalized.split("/")
    pyside_index = next((i for i, part in enumerate(parts)
                         if part.lower() == "pyside6"), None)
    if pyside_index is None:
        return None
    return "/".join(parts[pyside_index + 1:]).lower()


def is_excluded_qt_entry(dest_name) -> bool:
    rest = _pyside6_rest(dest_name)
    if rest is None:
        return False
    name = rest.rsplit("/", 1)[-1]
    if rest.startswith("translations/") and name.endswith(".qm"):
        return name not in KEEP_QT_TRANSLATIONS
    if rest.startswith("plugins/"):
        return rest not in ALLOWED_QT_PLUGINS
    return rest in EXCLUDED_QT_BINARIES


def filter_qt_entries(entries):
    return [entry for entry in entries if not is_excluded_qt_entry(entry[0])]


def validate_qt_entries(entries) -> None:
    rests = []
    for entry in entries:
        rest = _pyside6_rest(entry[0])
        if rest is not None:
            rests.append(rest)
    rest_set = set(rests)
    missing = sorted(REQUIRED_QT_ENTRIES - rest_set)
    if missing:
        raise SystemExit(
            "ImageTaggerGUI.spec: Qt bundle filter validation failed; missing "
            "required entries: " + ", ".join(missing))
    excluded_present = sorted(
        {rest.rsplit("/", 1)[-1] for rest in rests
         if rest.rsplit("/", 1)[-1] in EXCLUDED_QT_BINARIES})
    if excluded_present:
        raise SystemExit(
            "ImageTaggerGUI.spec: Qt bundle filter validation failed; excluded "
            "binaries are still present: " + ", ".join(excluded_present))
    stray_translations = sorted(
        {rest for rest in rests
         if rest.endswith(".qm") and "translations/" in rest
         and rest.rsplit("/", 1)[-1] not in KEEP_QT_TRANSLATIONS})
    if stray_translations:
        raise SystemExit(
            "ImageTaggerGUI.spec: Qt bundle filter validation failed; unexpected "
            "translations remain: " + ", ".join(stray_translations))
    stray_plugins = sorted(
        {rest for rest in rests if "plugins/" in rest
         and rest[rest.index("plugins/"):] not in ALLOWED_QT_PLUGINS})
    if stray_plugins:
        raise SystemExit(
            "ImageTaggerGUI.spec: Qt bundle filter validation failed; unexpected "
            "plugins remain: " + ", ".join(stray_plugins))
