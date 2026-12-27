# Copyright © 2026 Learnlysis. Licensed under the MIT License.
# Licensed under the MIT License; see the repository root LICENSE file.
"""视频播放模块 VideoPlayerModule。"""

import os
import sys
import time
import re

from PySide6.QtWidgets import QWidget, QPushButton, QLineEdit, QSlider, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, QListWidget, QListView, QMessageBox, QLayout, QGridLayout, QScrollArea, QGraphicsOpacityEffect, QToolTip
from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
from PySide6.QtMultimediaWidgets import QVideoWidget
from PySide6.QtCore import Qt, QUrl, QTimer, Signal
from PySide6.QtGui import QIntValidator, QColor, QPalette, QCursor

import theme
import user_state
from language import tr

# 让 Qt 多媒体优先使用 Windows Media Foundation 后端（MFPlayerService）：它调用系统原生解码器，
# MP4/H.264、MOV、MKV 等开箱即播；默认的 DirectShow 后端在缺解码器时无法播放 MP4。
# 必须在创建 QMediaPlayer 之前设置：本模块一被导入就设置，而 QMediaPlayer 只在 __init__ 中创建，
# 因此无论程序从哪个入口启动都能生效；若插件缺失 Qt 会自动回退，不影响 AVI 等既有格式。
os.environ.setdefault("QT_MULTIMEDIA_PREFERRED_PLUGINS", "windowsmediafoundation")

if sys.platform == "win32":
    import ctypes


def _refresh_native_bg(widget):
    """让原生窗体立即按当前 palette 重画整块客户区。

    QVideoWidget 有自己的 HWND：Qt 的 repaint()/update() 只会把缓存的旧位图贴回屏幕，
    不会让 Win32 客户区失效，所以主题切换后即使 palette 已改，屏幕上仍是旧底色。
    InvalidateRect(bErase=TRUE) 触发 WM_ERASEBKGND，Qt 在里面用当前 palette 重新填底，
    切换瞬间即同步；非 Windows 平台没有这层缓存，走常规 update() 即可。
    """
    if sys.platform != "win32":
        widget.update()
        return
    try:
        hwnd = ctypes.c_void_p(int(widget.winId()))
        user32 = ctypes.windll.user32
        user32.InvalidateRect(hwnd, None, True)
        user32.UpdateWindow(hwnd)
    except Exception:
        # 刷新失败只是旧色多留一帧，不能拖垮主题切换
        widget.update()


SEEK_STEP = 5  # 快进/快退步长（秒）
SPEEDS = (("0.25×", 0.25), ("0.5×", 0.5), ("0.75×", 0.75), ("1.0×", 1.0),
          ("1.25×", 1.25), ("1.5×", 1.5), ("2.0×", 2.0))
# 打开视频对话框的过滤器：默认展示所有常见视频容器，兼容 MP4/AVI/MKV/MOV 等。
# 能否真正播放取决于系统解码器与多媒体后端（见 main.py 的 WMF 设置）。
VIDEO_FILTER = (
    "所有视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv *.flv *.webm *.mpg *.mpeg *.m4v *.3gp *.ts *.rmvb);;"
    "MP4 (*.mp4);;AVI (*.avi);;MKV (*.mkv);;MOV (*.mov);;WMV (*.wmv);;"
    "FLV (*.flv);;WebM (*.webm);;所有文件 (*)"
)

class VideoPlayerModule(QWidget):
    # 片段起点变更信号：编码区“当前时间点”等外部展示跟随此值刷新
    segment_start_changed = Signal(int)
    logical_position_changed = Signal(int)
    videos_changed = Signal()
    _current_position = 0

    @property
    def current_position(self):
        """当前播放片段的起点（秒）。"""
        return self._current_position

    @current_position.setter
    def current_position(self, seconds):
        # 写成属性：所有既有赋值语句自动广播变更，无需逐处补发信号
        self._current_position = seconds
        self.segment_start_changed.emit(seconds)

    def __init__(self):
        super().__init__()
        self.current_file_path = ""
        self.segment_duration = 10
        self.current_speed = 1.0
        self._tracks = []
        self._video_layout = "horizontal"
        self._audio_path = None
        self._running = False
        self._pending_until = None
        self._pending_seek = None
        self._segment_end = None
        self._controls_collapsed = False
        self.initUI()
        self.current_position = 0

    def initUI(self):
        layout = QHBoxLayout(self)
        layout.setSizeConstraint(QLayout.SetNoConstraint)
        layout.setContentsMargins(16, 12, 16, 16)
        layout.setSpacing(0)
        # 整块面板是一张卡片：视频舞台 → 播放条 → 参数行 → 播放列表
        panel = QWidget()
        panel.setProperty("card", True)
        self.panel = panel
        # 不给面板加 QGraphicsEffect：它会把子树重绘进位图，
        # 原生 QVideoWidget 进不了这张位图，还会随每帧刷新拖慢整块面板；
        # 投影改在 paintEvent 里手绘（见 paintEvent）
        panel_layout = QVBoxLayout(panel)
        self.panel_layout = panel_layout
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(0)
        layout.addWidget(panel)
        # 视频显示区域
        self.video_widget = QVideoWidget()
        # 占位底色走 palette（见 _apply_placeholder_bg）；开 autofill 兜底，
        # 保证全屏/原生窗体路径下背景依旧被填上
        self.video_widget.setAutoFillBackground(True)
        self._apply_placeholder_bg()
        video_stage = QWidget()
        self.video_stage = video_stage
        video_stage.setProperty("videoStage", True)
        video_stage.setMinimumHeight(200)
        stage_layout = QVBoxLayout(video_stage)
        stage_layout.setContentsMargins(6, 6, 6, 6)
        stage_layout.setSpacing(0)
        self.track_scroll = QScrollArea()
        self.track_scroll.setWidgetResizable(True)
        self.track_scroll.setFrameShape(QScrollArea.NoFrame)
        self.track_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.track_host = QWidget()
        self.track_grid = QGridLayout(self.track_host)
        self.track_grid.setContentsMargins(0, 0, 0, 0)
        self.track_grid.setSpacing(6)
        self.track_scroll.setWidget(self.track_host)
        stage_layout.addWidget(self.track_scroll)
        self.track_grid.addWidget(self.video_widget, 0, 0)
        panel_layout.addWidget(video_stage, 1)
        # The permanent, thin hover strip keeps a stable reopening target even
        # while the controls are hidden. Only the button itself fades out.
        self.controls_handle = QWidget(panel)
        self.controls_handle.setFixedHeight(24)
        handle_layout = QHBoxLayout(self.controls_handle)
        handle_layout.setContentsMargins(0, 0, 0, 0)
        handle_layout.setSpacing(0)
        self.controls_toggle_button = QPushButton(self.controls_handle)
        self.controls_toggle_button.setProperty("btn", "videoCollapse")
        self.controls_toggle_button.setFixedSize(52, 18)
        self.controls_toggle_button.setCursor(Qt.PointingHandCursor)
        # Keyboard users can Tab to the handle; a mouse click does not leave
        # it focused (and therefore visible) once the pointer moves away.
        self.controls_toggle_button.setFocusPolicy(Qt.TabFocus)
        self._controls_handle_opacity = QGraphicsOpacityEffect(self.controls_toggle_button)
        self._controls_handle_opacity.setOpacity(0.0)
        self.controls_toggle_button.setGraphicsEffect(self._controls_handle_opacity)
        theme.bind_icon(self.controls_toggle_button, "chevron-down", 16)
        self.controls_toggle_button.setToolTip(tr("收起视频操作栏"))
        self.controls_toggle_button.setAccessibleName(tr("收起视频操作栏"))
        self.controls_toggle_button.clicked.connect(self.toggle_video_controls)
        handle_layout.addStretch(1)
        handle_layout.addWidget(self.controls_toggle_button)
        handle_layout.addStretch(1)
        panel_layout.addWidget(self.controls_handle)
        # All lower controls remain alive; collapsing is a layout operation,
        # not a restart or a change to playback/session state.
        self.controls_panel = QWidget(panel)
        self.controls_layout = QVBoxLayout(self.controls_panel)
        self.controls_layout.setContentsMargins(0, 0, 0, 0)
        self.controls_layout.setSpacing(10)
        panel_layout.addWidget(self.controls_panel)
        # Poll the small boundary area instead of relying on mouse events from
        # QVideoWidget's native window, which differ across Qt backends.
        self._controls_hover_timer = QTimer(self)
        self._controls_hover_timer.setInterval(65)
        self._controls_hover_timer.timeout.connect(self._refresh_controls_handle)
        # 不要传 QMediaPlayer.VideoSurface：该 flag 要求后端提供 QVideoSurfaceControl，
        # 而 WMF 后端只提供 QVideoWindowControl，会导致 Qt 跳过 WMF、回退到 DirectShow，
        # 进而使 MP4 因缺解码器而无法播放（实测：加 flag=DirectShow 放不了，不加 flag=MFPlayerService 正常播）。
        # QVideoWidget 走窗口输出即可，无需该 flag。
        self.media_player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.media_player.setAudioOutput(self.audio_output)
        self.media_player.setVideoOutput(self.video_widget)
        # 播放控制按钮（纯图标，语义靠 tooltip 承载）
        self.replay_button = QPushButton()
        self.replay_button.setProperty("btn", "round")
        self.replay_button.setFixedSize(30, 30)
        self.replay_button.setToolTip("重播上一片段")
        theme.bind_icon(self.replay_button, "replay", 15)
        self.rewind_button = QPushButton()
        self.rewind_button.setProperty("btn", "round")
        self.rewind_button.setFixedSize(30, 30)
        self.rewind_button.setToolTip(f"快退 {SEEK_STEP} 秒")
        theme.bind_icon(self.rewind_button, "skip-back", 15)
        self.play_button = QPushButton()
        self.play_button.setProperty("btn", "play")
        self.play_button.setFixedSize(36, 36)
        self.play_button.setToolTip("播放")
        theme.bind_icon(self.play_button, "play", 16, "#FFFFFF")
        self.forward_button = QPushButton()
        self.forward_button.setProperty("btn", "round")
        self.forward_button.setFixedSize(30, 30)
        self.forward_button.setToolTip(f"快进 {SEEK_STEP} 秒")
        theme.bind_icon(self.forward_button, "skip-forward", 15)
        self.jump_button = QPushButton()
        self.jump_button.setProperty("btn", "round")
        self.jump_button.setFixedSize(30, 30)
        self.jump_button.setToolTip("跳转到指定时间")
        theme.bind_icon(self.jump_button, "jump", 15)
        # 进度控制区域
        self.progress_slider = QSlider(Qt.Horizontal)
        if sys.platform == "darwin":
            self.progress_slider.setProperty("macOptimized", True)
            self.progress_slider.setMinimumHeight(24)
        self.progress_slider.setRange(0, 0)
        self.progress_slider.setToolTip("播放进度")
        self.current_time_label = QLabel("00:00 / 00:00")
        self.current_time_label.setProperty("timecode", True)
        self.current_time_label.setAlignment(Qt.AlignCenter)
        # 预留过一小时时长“1:23:45 / 1:23:45”的宽度，否则文本会被裁掉
        self.current_time_label.setFixedWidth(132)
        # 播放速度
        self.speed_combo = QComboBox()
        self.speed_combo.setProperty("pill", True)
        self.speed_combo.setFixedSize(78, 30)
        self.speed_combo.setToolTip("播放速度")
        speed_view = QListView()
        speed_view.setObjectName("speedPopup")
        speed_view.setSpacing(2)
        speed_view.setMinimumWidth(112)
        self.speed_combo.setView(speed_view)
        # 容器可能被 Qt 重建，改用绑定器持续施加圆角弹层配方（含 mask 兜底）
        theme.bind_combo_popup(self.speed_combo)
        transport_layout = QHBoxLayout()
        transport_layout.setContentsMargins(2, 0, 2, 0)
        transport_layout.setSpacing(8)
        transport_layout.addWidget(self.replay_button)
        transport_layout.addWidget(self.rewind_button)
        transport_layout.addWidget(self.play_button)
        transport_layout.addWidget(self.forward_button)
        transport_layout.addSpacing(8)
        transport_layout.addWidget(self.current_time_label)
        transport_layout.addWidget(self.progress_slider, 1)
        transport_layout.addWidget(self.speed_combo)
        self.controls_layout.addLayout(transport_layout)
        # 片段时长与时间点跳转
        self.jump_inpouthour = QLineEdit()
        self.jump_inpouthour.setPlaceholderText("时")
        self.jump_inpouthour.setAlignment(Qt.AlignCenter)
        self.jump_inpouthour.setFixedSize(44, 30)
        self.jump_inpouthour.setToolTip("跳转到的小时（留空视为 0）")
        self.jump_inpouthour.setValidator(QIntValidator(0, 23, self))
        self.jump_inputlabelhour = QLabel(':')
        self.jump_inputlabelhour.setAlignment(Qt.AlignCenter)
        self.jump_inputlabelhour.setFixedWidth(8)
        self.jump_inputmin = QLineEdit()
        self.jump_inputmin.setPlaceholderText("分")
        self.jump_inputmin.setAlignment(Qt.AlignCenter)
        self.jump_inputmin.setFixedSize(44, 30)
        self.jump_inputmin.setToolTip("跳转到的分钟")
        self.jump_inputlabel = QLabel(':')
        self.jump_inputlabel.setAlignment(Qt.AlignCenter)
        self.jump_inputlabel.setFixedWidth(8)
        self.jump_input = QLineEdit()
        self.jump_input.setPlaceholderText("秒")
        self.jump_input.setAlignment(Qt.AlignCenter)
        self.jump_input.setFixedSize(44, 30)
        self.jump_input.setToolTip("跳转到的秒")
        # 添加整数验证器，限制输入范围为 0~59
        self.jump_inputmin.setValidator(QIntValidator(0, 59, self))
        self.jump_input.setValidator(QIntValidator(0, 59, self))
        self.duration_slider = QSlider(Qt.Horizontal)
        if sys.platform == "darwin":
            self.duration_slider.setProperty("macOptimized", True)
            self.duration_slider.setMinimumHeight(24)
        self.duration_slider.setRange(1, 30)  # 默认最大为30秒
        self.duration_slider.setValue(10)     # 默认播放10秒
        self.duration_slider.setMinimumWidth(120)
        self.duration_slider.setToolTip("每个片段自动播放的时长")
        self.time_label = QLabel(f"片段时长 {self.duration_slider.value()} 秒")
        self.time_label.setProperty("hint", True)
        param_layout = QHBoxLayout()
        param_layout.setContentsMargins(2, 0, 2, 0)
        param_layout.setSpacing(8)
        param_layout.addWidget(self.time_label)
        param_layout.addWidget(self.duration_slider, 1)
        param_layout.addSpacing(12)
        param_layout.addWidget(self.jump_inpouthour)
        param_layout.addWidget(self.jump_inputlabelhour)
        param_layout.addWidget(self.jump_inputmin)
        param_layout.addWidget(self.jump_inputlabel)
        param_layout.addWidget(self.jump_input)
        param_layout.addWidget(self.jump_button)
        self.controls_layout.addLayout(param_layout)
        # Audio routing and arrangement are independent of the shared clock.
        settings_row = QHBoxLayout()
        settings_row.setContentsMargins(2, 0, 2, 0)
        settings_row.setSpacing(8)
        audio_label = QLabel(tr("声音来源"))
        audio_label.setProperty("hint", True)
        self.audio_source_combo = QComboBox()
        self.audio_source_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.audio_source_combo.setMinimumContentsLength(9)
        self.audio_source_combo.setToolTip(tr("仅播放选中视频的声音"))
        self.audio_source_combo.addItem(tr("静音"), "")
        self.audio_source_combo.setEnabled(False)
        theme.bind_combo_popup(self.audio_source_combo)
        layout_label = QLabel(tr("视频布局"))
        layout_label.setProperty("hint", True)
        self.video_layout_combo = QComboBox()
        self.video_layout_combo.addItem(tr("左右布局"), "horizontal")
        self.video_layout_combo.addItem(tr("上下布局"), "vertical")
        self.video_layout_combo.setToolTip(tr("切换视频显示方向，不影响播放"))
        theme.bind_combo_popup(self.video_layout_combo)
        settings_row.addWidget(audio_label)
        settings_row.addWidget(self.audio_source_combo, 1)
        settings_row.addSpacing(6)
        settings_row.addWidget(layout_label)
        settings_row.addWidget(self.video_layout_combo)
        self.controls_layout.addLayout(settings_row)
        self.audio_source_combo.currentIndexChanged.connect(self._on_audio_selection)
        self.video_layout_combo.currentIndexChanged.connect(self._on_layout_selection)
        # 播放列表
        self.file_label = QLabel("视频列表")
        self.file_label.setProperty("section", True)
        self.open_button = QPushButton()
        self.open_button.setProperty("btn", "round")
        self.open_button.setFixedSize(30, 30)
        self.open_button.setToolTip("打开视频文件")
        theme.bind_icon(self.open_button, "folder", 15)
        self.file_list = QListWidget()
        self.file_list.setMaximumHeight(132)
        self.file_list.setSpacing(2)
        self.file_list.setTextElideMode(Qt.ElideRight)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.file_list.setToolTip(tr("双击设为主视频；所有视频同步播放"))
        playlist_header = QHBoxLayout()
        playlist_header.setContentsMargins(2, 0, 2, 0)
        playlist_header.setSpacing(8)
        playlist_header.addWidget(self.file_label)
        playlist_header.addStretch()
        self.remove_video_button = QPushButton(tr("移除"))
        self.remove_video_button.setToolTip(tr("移除选中视频"))
        self.remove_video_button.clicked.connect(self.remove_selected_video)
        playlist_header.addWidget(self.remove_video_button)
        playlist_header.addWidget(self.open_button)
        self.controls_layout.addLayout(playlist_header)
        self.controls_layout.addWidget(self.file_list)
        # 初始化组件
        self._init_components()

    def set_compact_layout(self, compact):
        """低高度时压缩可伸缩区域，保留全部核心控件。"""
        compact = bool(compact)
        if getattr(self, "_compact_layout", None) == compact:
            return
        self._compact_layout = compact
        self.video_stage.setMinimumHeight(140 if compact else 200)
        self.file_list.setMaximumHeight(76 if compact else 132)
        margins = (8, 8, 8, 8) if compact else (12, 12, 12, 12)
        self.panel_layout.setContentsMargins(*margins)
        self.controls_layout.setSpacing(6 if compact else 10)
        self.controls_handle.setFixedHeight(20 if compact else 24)
        self.updateGeometry()
    def toggle_video_controls(self):
        self.set_video_controls_collapsed(not self._controls_collapsed)

    def set_video_controls_collapsed(self, collapsed):
        collapsed = bool(collapsed)
        if collapsed == self._controls_collapsed:
            return
        self._controls_collapsed = collapsed
        self.controls_panel.setVisible(not collapsed)
        theme.set_icon(self.controls_toggle_button,
                       "chevron-up" if collapsed else "chevron-down", 16)
        label = tr("展开视频操作栏" if collapsed else "收起视频操作栏")
        self.controls_toggle_button.setToolTip(label)
        self.controls_toggle_button.setAccessibleName(label)
        self.panel_layout.activate()
        self.updateGeometry()
        self._refresh_controls_handle()

    def _refresh_controls_handle(self):
        if not self.controls_handle.isVisible():
            return
        # Reveal anywhere across the thin divider and a small tolerance just
        # above/below it. The target follows the video edge after resizing.
        cursor = self.controls_handle.mapFromGlobal(QCursor.pos())
        near = self.controls_handle.rect().adjusted(0, -8, 0, 8).contains(cursor)
        opacity = 1.0 if near or self.controls_toggle_button.hasFocus() else 0.0
        if self._controls_handle_opacity.opacity() != opacity:
            self._controls_handle_opacity.setOpacity(opacity)

    def showEvent(self, event):
        super().showEvent(event)
        self._controls_hover_timer.start()
        self._refresh_controls_handle()

    def hideEvent(self, event):
        self._controls_hover_timer.stop()
        self._controls_handle_opacity.setOpacity(0.0)
        super().hideEvent(event)

    def _init_components(self):
        # 初始化播放器组件
        for label, rate in SPEEDS:
            self.speed_combo.addItem(label, rate)
        self.speed_combo.setCurrentIndex(3)
        # 信号连接
        self.open_button.clicked.connect(self.open_file)
        self.file_list.itemDoubleClicked.connect(self.load_video_from_list)
        # 恢复存档时 main_window 会直接往列表里 addItem，规范显示要走同一个入口
        self.file_list.model().rowsInserted.connect(self.normalize_playlist)
        self.play_button.clicked.connect(self.play_segment)
        self.replay_button.clicked.connect(self.replay_segment)
        self.rewind_button.clicked.connect(lambda: self.seek_by(-SEEK_STEP))
        self.forward_button.clicked.connect(lambda: self.seek_by(SEEK_STEP))
        self.jump_button.clicked.connect(self.jump_to_time)
        self.duration_slider.valueChanged.connect(self.update_duration)
        self.speed_combo.currentIndexChanged.connect(self.change_speed)
        self.progress_slider.sliderMoved.connect(self.set_position)
        self.media_player.positionChanged.connect(self.update_progress_bar)
        self.media_player.durationChanged.connect(self.update_duration_bar)
        self.media_player.durationChanged.connect(self._preview_primary)
        self.media_player.playbackStateChanged.connect(self.update_play_icon)
        self.media_player.errorOccurred.connect(self.handle_media_error)
        self.media_player.mediaStatusChanged.connect(self._on_media_status_changed)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_progress)
        # 主题切换后原生 QVideoWidget 不会立即重画，订阅信号同步更新占位背景
        theme.themeChanged.connect(self._on_theme_changed)
    def paintEvent(self, event):
        """给视频卡片补上与其他模块一致的投影（含原生窗体，不能用图形效果）。"""
        super().paintEvent(event)
        theme.paint_card_shadow(self, getattr(self, "panel", None))
    def _apply_placeholder_bg(self):
        """把当前主题的占位色直写 QVideoWidget 的 palette。

        无视频时 QVideoWidget::paintEvent 就是用 palette().color(QPalette::Window) 填底，
        所以颜色跟着 token 走；不走样式表是因为 QSS 对原生窗体要等延迟的 style polish。
        只改 palette 屏幕不会立即变（见 _refresh_native_bg）。
        """
        for widget in [self.video_widget] + [t["widget"] for t in self._tracks[1:]]:
            pal = widget.palette()
            pal.setColor(QPalette.Window, QColor(theme.tokens()["video_bg"]))
            widget.setPalette(pal)
            widget.update()
    def _on_theme_changed(self, _mode):
        """主题切换后立即重绘视频占位背景，避免原生窗体残留旧色。"""
        self._apply_placeholder_bg()
        self.update()
        if not self.video_widget.isVisible():
            # 还没显示就不用强刷：下次显示时本来就会用新 palette 首次绘制
            return
        if self.media_player.mediaStatus() in (QMediaPlayer.MediaStatus.NoMedia,
                                               QMediaPlayer.MediaStatus.InvalidMedia):
            # 无画面：屏上看到的就是占位底色，失效整块原生客户区立即换上新色
            _refresh_native_bg(self.video_widget)
        else:
            # 有画面：视频帧盖住底色，失效重画反而会让占位色在画面上闪一下
            self.video_widget.update()
    def play_segment(self):
        if self._running or self._pending_until is not None:
            self._pause_all()
        else:
            self._request_segment()

    def _request_segment(self):
        if not self._tracks:
            return
        # Commit a still-focused start input before temporarily disabling edits.
        for track in self._tracks:
            self._commit_offset(track)
        self._pause_all()
        self._pending_until = time.monotonic() + 10
        for track in self._tracks:
            track["offset_input"].setEnabled(False)
        self._set_playing_icon(True)
        self.timer.start(50)
        self._try_start_segment()

    def _try_start_segment(self):
        if self._pending_until is None:
            return
        if time.monotonic() >= self._pending_until:
            self._pause_all()
            QMessageBox.warning(self, tr("无法播放"), tr("视频尚未就绪，请检查文件后重试。"))
            return
        if not all(t["player"].isAvailable() and t["player"].duration() > 0
                   and t["player"].isSeekable() for t in self._tracks):
            return
        duration = self.logical_duration()
        start = self.current_position * 1000
        if start >= duration:
            self._pause_all()
            if duration == 0:
                QMessageBox.warning(self, tr("无法播放"), tr("视频没有共同的可播放区间，请检查各视频起点。"))
            return
        if self._pending_seek != start:
            self._pending_seek = start
            self._seek_all(start)
        # Wait for all asynchronous seeks to reach the intended source positions.
        if any(abs(t["player"].position() - (start + t["offset"])) > 100 for t in self._tracks):
            return
        self._pending_until = None
        self._pending_seek = None
        self._segment_end = min(start + self.segment_duration * 1000, duration)
        self._running = True
        for track in self._tracks:
            track["offset_input"].setEnabled(False)
            track["player"].play()
        self._set_playing_icon(True)

    def _pause_all(self):
        self._running = False
        self._pending_until = None
        self._pending_seek = None
        self._segment_end = None
        self.timer.stop()
        for track in self._tracks:
            track["player"].pause()
            track["offset_input"].setEnabled(True)
        self._set_playing_icon(False)

    def logical_position(self, raw=None):
        if raw is None:
            raw = self.media_player.position() if self._tracks else 0
        # Some Qt5 backends return an uninitialized qint64 before loading.
        # QSlider and the public position signal accept signed 32-bit values.
        if not 0 <= raw <= 2147483647:
            return 0
        offset = self._tracks[0]["offset"] if self._tracks else 0
        return max(0, raw - offset)

    def logical_duration(self):
        if not self._tracks:
            return 0
        if any(t["player"].duration() <= 0 for t in self._tracks):
            return 0
        return max(0, min(t["player"].duration() - t["offset"] for t in self._tracks))

    def _seek_all(self, position):
        position = max(0, int(position))
        for track in self._tracks:
            track["player"].setPosition(position + track["offset"])
        self.update_progress_bar(position + (self._tracks[0]["offset"] if self._tracks else 0))

    def _on_media_status_changed(self, status):
        """Qt 6 异步设置 source；媒体状态变化后更新视频占位层。"""
        if status in (QMediaPlayer.MediaStatus.NoMedia,
                      QMediaPlayer.MediaStatus.InvalidMedia):
            _refresh_native_bg(self.video_widget)
    def replay_segment(self):
        if not self._tracks:
            return
        self.current_position = max(0, self.current_position - self.segment_duration)
        self._request_segment()

    def seek_by(self, delta_seconds):
        duration = self.logical_duration()
        if duration <= 0:
            return
        self.set_position(max(0, min(self.logical_position() + delta_seconds * 1000, duration)))

    def update_play_icon(self, state):
        self._set_playing_icon(self._running or self._pending_until is not None
                               or state == QMediaPlayer.PlaybackState.PlayingState)

    def _set_playing_icon(self, playing):
        theme.set_icon(self.play_button, "pause" if playing else "play", 16, "#FFFFFF")
        self.play_button.setToolTip(tr("暂停" if playing else "播放"))

    def handle_media_error(self, _error):
        self._track_error(self.media_player, self.current_file_path)

    def _track_error(self, player, path):
        if not any(t["player"] is player for t in self._tracks):
            return
        self._pause_all()
        detail = player.errorString()
        QMessageBox.warning(self, tr("无法播放"),
                            tr("该视频无法播放，请检查格式或解码器。") + "\n" + path + "\n" + detail)

    def jump_to_time(self):
        try:
            # 获取用户输入的时、分和秒（时留空视为 0）
            hours_text = self.jump_inpouthour.text().strip()
            minutes_text = self.jump_inputmin.text()
            seconds_text = self.jump_input.text()
            if not minutes_text or not seconds_text:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("无效输入")
                msg_box.setText("请输入有效的分与秒！")
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.exec()
                return
            hours = int(hours_text) if hours_text else 0
            minutes = int(minutes_text)
            seconds = int(seconds_text)
            if not 0 <= hours <= 23 or not 0 <= minutes <= 59 or not 0 <= seconds <= 59:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("无效输入")
                msg_box.setText("时须在 0~23，分与秒须在 0~59 之间！")
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.exec()
                return
            # 计算总秒数
            time_point = hours * 3600 + minutes * 60 + seconds
            # 获取视频总时长（秒）
            total_duration = self.logical_duration() // 1000
            # 判断是否超过总时长
            if time_point > total_duration:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("无效时间")
                msg_box.setText("跳转时间超过视频总时长")
                msg_box.setIcon(QMessageBox.Warning)
                msg_box.exec()
                return
            # 设置当前播放位置
            self.set_position(time_point * 1000)
        except ValueError:
            QMessageBox.warning(self, "无效输入", "请输入有效的数字！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"跳转失败: {str(e)}")
    def update_duration(self, value):
        self.segment_duration = value
        self.time_label.setText(f"片段时长 {value} 秒")
    def change_speed(self, index):
        self.current_speed = float(self.speed_combo.itemData(index))
        for track in self._tracks:
            track["player"].setPlaybackRate(self.current_speed)
    def open_file(self):
        files = user_state.open_file_names(self, user_state.BUCKET_VIDEO,
                                          "打开视频文件", VIDEO_FILTER)
        if files:
            self.add_to_playlist(files)
    def add_to_playlist(self, files):
        entries = self.video_entries()
        known = {entry["path"] for entry in entries}
        for path in files:
            if path and os.path.isfile(path) and path not in known:
                entries.append({"path": path, "offset_ms": 0})
                known.add(path)
        if entries != self.video_entries():
            self.restore_videos(entries)

    def video_entries(self):
        return [{"path": t["path"], "offset_ms": t["offset"]} for t in self._tracks]

    def video_settings(self):
        return {"layout": self._video_layout, "audio_path": self._audio_path}

    def _on_audio_selection(self, index):
        if index < 0 or not self._tracks:
            return
        self._audio_path = self.audio_source_combo.itemData(index)
        self._apply_audio_selection()
        self.videos_changed.emit()

    def _refresh_audio_sources(self, preferred):
        self.audio_source_combo.blockSignals(True)
        self.audio_source_combo.clear()
        self.audio_source_combo.addItem(tr("静音"), "")
        paths = [t["path"] for t in self._tracks]
        for index, path in enumerate(paths, 1):
            self.audio_source_combo.addItem(f"{index}. {os.path.basename(path)}", path)
            self.audio_source_combo.setItemData(index, path, Qt.ToolTipRole)
        if paths:
            # Keep the user's selected source even if the primary video changes.
            self._audio_path = preferred if preferred == "" or preferred in paths else paths[0]
        else:
            self._audio_path = None
        index = self.audio_source_combo.findData(self._audio_path)
        self.audio_source_combo.setCurrentIndex(max(0, index))
        self.audio_source_combo.setEnabled(bool(paths))
        self.audio_source_combo.blockSignals(False)
        self._apply_audio_selection()

    def _apply_audio_selection(self):
        # Mute first, then unmute the chosen stream so switching never mixes sound.
        for track in self._tracks:
            track["audio"].setMuted(True)
        for track in self._tracks:
            if track["path"] == self._audio_path:
                track["audio"].setMuted(False)
                break

    def _on_layout_selection(self, index):
        if index >= 0:
            self.set_video_layout(self.video_layout_combo.itemData(index))

    def set_video_layout(self, direction):
        if direction not in ("horizontal", "vertical"):
            direction = "horizontal"
        if direction == self._video_layout:
            return
        self._video_layout = direction
        self._sync_layout_combo()
        self._relayout_tracks()
        self.videos_changed.emit()

    def _sync_layout_combo(self):
        self.video_layout_combo.blockSignals(True)
        self.video_layout_combo.setCurrentIndex(self.video_layout_combo.findData(self._video_layout))
        self.video_layout_combo.blockSignals(False)

    def _relayout_tracks(self):
        # Move existing widgets (not players or sources), preserving playback.
        grid = self.track_grid
        for row in range(grid.rowCount()):
            grid.setRowStretch(row, 0)
        for column in range(grid.columnCount()):
            grid.setColumnStretch(column, 0)
        if not self._tracks:
            grid.setRowStretch(0, 1)
            grid.setColumnStretch(0, 1)
            return
        for track in self._tracks:
            grid.removeWidget(track["pane"])
        horizontal = self._video_layout == "horizontal"
        for i, track in enumerate(self._tracks):
            row, column = (0, i) if horizontal else (i, 0)
            grid.addWidget(track["pane"], row, column)
            grid.setRowStretch(row, 1)
            grid.setColumnStretch(column, 1)
        grid.invalidate()
        self.track_host.updateGeometry()

    def _set_source(self, player, path):
        player.setSource(QUrl.fromLocalFile(path) if path else QUrl())

    def clear_videos(self):
        self._pause_all()
        old_tracks, self._tracks = self._tracks, []
        for track in old_tracks:
            player = track["player"]
            player.stop()
            self._set_source(player, "")
            if player is self.media_player:
                self.video_widget.setParent(self.track_host)
            else:
                player.deleteLater()
            self.track_grid.removeWidget(track["pane"])
            track["pane"].hide()
            track["pane"].deleteLater()
        self.video_widget.setMinimumSize(0, 0)
        self.track_grid.addWidget(self.video_widget, 0, 0)
        self.video_widget.show()
        self.current_file_path = ""
        self.file_list.clear()
        self.current_position = 0
        self.update_duration_bar(0)
        self.update_progress_bar(0)
        self._refresh_audio_sources(None)
        self._relayout_tracks()

    def restore_videos(self, entries, legacy_path="", settings=None):
        # Internal playlist edits keep settings; a session restore supplies its own.
        preferences = self.video_settings() if settings is None else (
            settings if isinstance(settings, dict) else {})
        preferred_audio = preferences.get("audio_path")
        layout = preferences.get("layout", "horizontal")
        self._video_layout = layout if layout in ("horizontal", "vertical") else "horizontal"
        self._sync_layout_combo()
        if entries is None:
            entries = [{"path": legacy_path, "offset_ms": 0}] if legacy_path else []
        if not isinstance(entries, list):
            entries = [{"path": legacy_path, "offset_ms": 0}] if legacy_path else []
        valid = []
        seen = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            path = entry.get("path")
            if not isinstance(path, str) or not os.path.isfile(path) or path in seen:
                continue
            try:
                offset = max(0, min(86400000, int(entry.get("offset_ms", 0))))
            except (ValueError, TypeError, OverflowError):
                offset = 0
            valid.append((path, offset))
            seen.add(path)
        self.clear_videos()
        if not valid:
            self.videos_changed.emit()
            return
        self.current_file_path = valid[0][0]
        self.track_grid.removeWidget(self.video_widget)
        for i, (path, offset) in enumerate(valid):
            pane = QWidget()
            pane.setMinimumWidth(165)
            layout = QVBoxLayout(pane)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(4)
            title = QLabel(os.path.basename(path))
            title.setProperty("videoTitle", True)
            title.setToolTip(path)
            title.setWordWrap(True)
            layout.addWidget(title)
            if i == 0:
                player, widget, audio = self.media_player, self.video_widget, self.audio_output
            else:
                player, widget = QMediaPlayer(self), QVideoWidget()
                audio = QAudioOutput(player)
                audio.setMuted(True)
                player.setAudioOutput(audio)
                player.setVideoOutput(widget)
                player.durationChanged.connect(self.update_duration_bar)
                player.errorOccurred.connect(lambda _e, p=player, f=path: self._track_error(p, f))
            widget.setMinimumSize(0, 100)
            widget.setAutoFillBackground(True)
            layout.addWidget(widget, 1)
            offset_row = QHBoxLayout()
            offset_row.setContentsMargins(0, 0, 0, 0)
            offset_row.setSpacing(5)
            offset_label = QLabel(tr("起点："))
            offset_label.setProperty("hint", True)
            offset_input = QLineEdit(self._format_offset(offset))
            offset_input.setAlignment(Qt.AlignCenter)
            offset_input.setReadOnly(False)
            offset_input.setMaxLength(18)
            offset_input.setPlaceholderText("00:00:00.000")
            offset_input.setToolTip(tr("输入秒数或时:分:秒，回车或离开输入框确认"))
            offset_label.setBuddy(offset_input)
            offset_row.addWidget(offset_label)
            offset_row.addWidget(offset_input, 1)
            layout.addLayout(offset_row)
            track = {"path": path, "offset": offset, "player": player, "widget": widget,
                     "audio": audio, "pane": pane, "offset_input": offset_input}
            self._tracks.append(track)
            offset_input.editingFinished.connect(lambda t=track: self._commit_offset(t))
            self.track_grid.addWidget(pane, i, 0)
            widget.show()
            player.setPlaybackRate(self.current_speed)
            if i:
                player.durationChanged.connect(lambda _d, t=track: self._preview_track(t))
            self.file_list.addItem(path)
        self._relayout_tracks()
        self._refresh_audio_sources(preferred_audio)
        self._apply_placeholder_bg()
        for track in self._tracks:
            self._set_source(track["player"], track["path"])
            track["player"].setPosition(track["offset"])
        self._apply_audio_selection()
        self.highlight_current_file()
        self.videos_changed.emit()

    def _preview_primary(self, _duration):
        if self._tracks:
            self._preview_track(self._tracks[0])

    def _preview_track(self, track):
        # A loaded/paused track should display the aligned first frame, without
        # advancing the shared coding clock or starting audio.
        if not any(t is track for t in self._tracks) or self._running or self._pending_until is not None:
            return
        player = track["player"]
        if player.duration() <= 0:
            return
        player.setPosition(min(track["offset"] + self.current_position * 1000, player.duration()))
        player.pause()

    @staticmethod
    def _format_offset(milliseconds):
        hours, remainder = divmod(milliseconds, 3600000)
        minutes, remainder = divmod(remainder, 60000)
        seconds, millis = divmod(remainder, 1000)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"

    @staticmethod
    def _parse_offset(text):
        # Accept either seconds (10.5), MM:SS or HH:MM:SS with milliseconds.
        parts = text.strip().split(":")
        if not 1 <= len(parts) <= 3 or not re.fullmatch(r"\d+(?:[.,]\d{1,3})?", parts[-1]):
            raise ValueError("invalid offset")
        if any(not re.fullmatch(r"\d+", part) for part in parts[:-1]):
            raise ValueError("invalid offset")
        seconds = float(parts[-1].replace(",", "."))
        if len(parts) > 1:
            if seconds >= 60 or (len(parts) == 3 and int(parts[-2]) >= 60):
                raise ValueError("invalid time")
            seconds += int(parts[-2]) * 60
            if len(parts) == 3:
                seconds += int(parts[0]) * 3600
        milliseconds = round(seconds * 1000)
        if not 0 <= milliseconds <= 86400000:
            raise ValueError("offset out of range")
        return milliseconds

    def _commit_offset(self, track):
        if not any(t is track for t in self._tracks):
            return
        edit = track["offset_input"]
        try:
            offset = self._parse_offset(edit.text())
            duration = track["player"].duration()
            if duration > 0 and offset >= duration:
                raise ValueError("offset exceeds duration")
        except (ValueError, OverflowError):
            edit.setText(self._format_offset(track["offset"]))
            QToolTip.showText(edit.mapToGlobal(edit.rect().bottomLeft()),
                              tr("请输入有效起点，且起点必须小于视频时长。"), edit)
            return
        self._change_offset(track, offset / 1000)

    def _change_offset(self, track, seconds):
        offset = round(seconds * 1000)
        track["offset_input"].setText(self._format_offset(offset))
        if offset == track["offset"]:
            return
        self._pause_all()
        track["offset"] = offset
        self.current_position = min(self.current_position, self.logical_duration() // 1000)
        self._seek_all(self.current_position * 1000)
        self.update_duration_bar(0)
        self.videos_changed.emit()

    def remove_selected_video(self):
        item = self.file_list.currentItem()
        if item is None:
            return
        path = item.data(Qt.UserRole) or item.text()
        self.restore_videos([e for e in self.video_entries() if e["path"] != path])

    def _find_playlist_item(self, file_path):
        """按完整路径找列表项：列表里只显文件名，去重不能靠文本比。"""
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if (item.data(Qt.UserRole) or item.text()) == file_path:
                return item
        return None

    def reveal_in_playlist(self, file_path):
        self.add_to_playlist([file_path])
        return file_path

    def normalize_playlist(self, *_args):
        """列表项统一显示文件名，完整路径存进 UserRole。"""
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            path = item.data(Qt.UserRole)
            if not path:
                path = item.text()
                item.setData(Qt.UserRole, path)
                item.setText(path.replace("\\", "/").rsplit("/", 1)[-1])
                item.setToolTip(path)
        self.highlight_current_file()
    def highlight_current_file(self):
        """高亮当前视频对应的列表项，替代原先的“当前文件”文字标签。"""
        if not self.current_file_path:
            return
        for i in range(self.file_list.count()):
            item = self.file_list.item(i)
            if item.data(Qt.UserRole) == self.current_file_path:
                self.file_list.setCurrentItem(item)
                return
    def load_video_from_list(self, item):
        path = item.data(Qt.UserRole) or item.text()
        entries = self.video_entries()
        self.restore_videos([e for e in entries if e["path"] == path] +
                            [e for e in entries if e["path"] != path])

    def load_video(self, file_path):
        self.restore_videos(None, file_path)

    def set_position(self, position):
        self._pause_all()
        position = max(0, min(int(position), self.logical_duration()))
        self.current_position = position // 1000
        self._seek_all(position)

    def update_progress(self):
        if self._pending_until is not None:
            self._try_start_segment()
            return
        if not self._running:
            return
        position = self.logical_position()
        # Stop the whole group at the shortest available interval, or at the selected clip end.
        limit = min(self._segment_end, self.logical_duration())
        ended = any(t["player"].mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia for t in self._tracks)
        if position >= limit or ended:
            self._pause_all()
            self._seek_all(limit)
            self.current_position = limit // 1000
            return
        # Use the primary video as the common playback clock; correct accumulating drift.
        for track in self._tracks[1:]:
            player = track["player"]
            expected = position + track["offset"]
            if abs(player.position() - expected) > 200:
                player.setPosition(expected)
        self.update_progress_bar(self.media_player.position())

    def update_progress_bar(self, position):
        logical = self.logical_position(position)
        self.progress_slider.setValue(logical)
        self.current_time_label.setText(
            f"{self.format_time(logical)} / {self.format_time(self.logical_duration())}")
        self.logical_position_changed.emit(logical)

    def update_duration_bar(self, _duration):
        self.progress_slider.setRange(0, min(self.logical_duration(), 2147483647))
        self.update_progress_bar(self.media_player.position() if self._tracks else 0)

    def format_time(self, milliseconds):
        seconds = int(milliseconds / 1000)
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        # 满一小时才补时位：短视频保持“05:12 / 58:40”的紧凑写法
        if hours:
            return f"{hours}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"
