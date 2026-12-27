# Copyright © 2026 Learnlysis. Licensed under the MIT License.
# Licensed under the MIT License; see the repository root LICENSE file.
"""Use PyInstaller's QtGui hook, minus Learnlysis's unused virtual keyboard plugin."""
import logging
from pathlib import Path

from PyInstaller.utils.hooks.qt import add_qt6_dependencies

hiddenimports, binaries, datas = add_qt6_dependencies(__file__)

# QtGui collects every platforminputcontexts plugin. Excluding the Python
# QtVirtualKeyboard module does not exclude the native plugin or its linked
# framework. Filter the plugin before PyInstaller expands native dependencies.
logger = logging.getLogger(__name__)
filtered_binaries = []
for source, destination in binaries:
    if Path(source).name.casefold() == "libqtvirtualkeyboardplugin.dylib":
        logger.info("Learnlysis: excluding unused Qt Virtual Keyboard plugin: %s", source)
    else:
        filtered_binaries.append((source, destination))
binaries = filtered_binaries
