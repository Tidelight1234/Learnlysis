"""Regression test for the macOS PyInstaller hook without a native Mac runner."""
from pathlib import Path
import runpy

from PyInstaller.utils.hooks import qt


def test_qtgui_hook_excludes_only_virtual_keyboard(monkeypatch):
    hook = Path(__file__).parent / "hooks" / "hook-PySide6.QtGui.py"
    unwanted = ("/qt/plugins/platforminputcontexts/libqtvirtualkeyboardplugin.dylib",
                "PySide6/Qt/plugins/platforminputcontexts")
    cocoa = ("/qt/plugins/platforms/libqcocoa.dylib", "PySide6/Qt/plugins/platforms")
    other = ("/qt/plugins/platforminputcontexts/libotherinput.dylib",
             "PySide6/Qt/plugins/platforminputcontexts")
    translations = [("/qt/translations/qt_en.qm", "PySide6/Qt/translations")]
    imports = ["PySide6.QtCore"]

    def original_hook(filename):
        assert Path(filename).name == hook.name
        return imports, [cocoa, unwanted, other], translations

    monkeypatch.setattr(qt, "add_qt6_dependencies", original_hook)
    result = runpy.run_path(str(hook))
    assert result["binaries"] == [cocoa, other]
    assert result["hiddenimports"] == imports
    assert result["datas"] == translations
