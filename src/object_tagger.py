# 主視窗：工具列、選單、快捷鍵、儲存標註等主要UI邏輯
# 更新日期: 2026-09-11
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QActionGroup, QImage, QKeySequence, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QSlider,
    QStatusBar,
    QStyle,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from ruamel.yaml import YAML
from send2trash import send2trash

from src.config import cfg
from src.core import AppState
from src.utils.const import IMAGE_EXTS
from src.image_widget import DrawingMode, ImageWidget
from src.dialogs import (
    CategorizeMediaDialog,
    ConvertSettingsDialog,
    LabelModeDialog,
    SetSam3ModelDialog,
    SetYoloModelDialog,
    TrainYoloDialog,
)
from src.utils.cropper import CROP_MODE_FIXED, compute_crops
from src.utils.dynamic_settings import save_settings, settings
from src.utils.file_handler import ConvertStats, file_h, split_train_val
from src.utils.img_handler import inferencer
from src.utils.func import getMaskPath, getXmlPath, imwrite_unicode, is_same_path
from src.utils.global_param import g_param
from src.utils.logger import getUniqueLogger
from src.utils.model import FileType, ModelType, PlayState, ShowImageCmd, ViewMode

log = getUniqueLogger(__file__)
yaml = YAML()

YOLO_LABELS_FOLDER = "labels"


class MainWindow(QMainWindow):
    def __init__(self):

        super().__init__()

        self.setWindowTitle("Image Tagger")

        # 設定最小尺寸
        self.setMinimumSize(500, 500)

        # Initialize state
        self.app_state = AppState()
        self._detect_after_load = False

        # 儲存
        self.save_action = QAction("Save", self)
        self.save_action.setToolTip(
            "儲存目前影像與標註 (依 Label Mode); 整張圖模式沒有框時等同存一張背景樣本"
        )
        self.save_action.triggered.connect(self.saveImgAndLabels)

        # 刪除畫錯的圖與標籤; 快捷鍵刻意與「刪除標註」的 Delete 區隔開, 避免想刪一個框
        # 卻誤刪整張圖。QAction 的 shortcut 會先於 keyPressEvent 攔到 Ctrl+Delete
        self.delete_pair_action = QAction("Delete Image && Label", self)
        self.delete_pair_action.setShortcut("Ctrl+Delete")
        self.delete_pair_action.setToolTip(
            "把目前的圖片與同名 .xml 一起丟到資源回收筒 (刪除前會先確認)"
        )
        self.delete_pair_action.triggered.connect(self.deletePairOfImgXml)

        # 標註的 undo / redo; QAction 的 shortcut 會先於 keyPressEvent 攔到,
        # 所以不必再去 keyPressEvent 裡處理 Ctrl+Z / Ctrl+Y
        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.setToolTip("還原上一步標註變更 (換檔後歸零)")
        self.undo_action.triggered.connect(self.undoAnnotation)

        self.redo_action = QAction("Redo", self)
        # Ctrl+Y 是 Windows 慣例, Ctrl+Shift+Z 是繪圖工具慣例, 兩個都收
        self.redo_action.setShortcuts(
            [QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")]
        )
        self.redo_action.setToolTip("重做被還原的標註變更")
        self.redo_action.triggered.connect(self.redoAnnotation)

        # Auto Save 依附於 Auto Detect, 只管自動產生的標註落檔, 故初始為 disabled。
        # 依附關係寫進選單文字, 選項灰掉時不必 hover 才知道原因
        self.auto_save_action = QAction("Auto Save (if Auto Detect)", self)
        self.auto_save_action.setCheckable(True)
        self.auto_save_action.setEnabled(False)
        self.auto_save_action.setToolTip(
            "開啟後, 自動偵測到的標註會直接落檔 (影片還含定時抽幀)。\n"
            "手動畫過的框本來就會存, 不受這個開關影響"
        )
        self.auto_save_action.triggered.connect(self.app_state.toggle_auto_save)

        self.save_mask_action = QAction("Save Mask", self)
        self.save_mask_action.setToolTip(
            "把目前畫出來的 mask 圖層單獨存成同名的 PNG (不含標註檔)"
        )
        self.save_mask_action.triggered.connect(self.saveMask)

        # 自動使用偵測 (GPU不好速度就會慢)
        self.auto_detect_action = QAction("Auto Detect", self)
        self.auto_detect_action.setCheckable(True)
        self.auto_detect_action.setToolTip("切換影格時自動偵測; 關閉時會一併關閉 Auto Save")
        self.auto_detect_action.triggered.connect(self.app_state.toggle_auto_detect)

        # 檔案相關動作
        self.open_folder_action = QAction("Open Folder", self)
        self.open_folder_action.setToolTip(
            "選擇要標註的素材資料夾, 從第一個檔開始; 下次啟動會自動回到上次的位置"
        )
        self.open_folder_action.triggered.connect(self.open_folder)

        # 狀態列
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready")
        # 常駐在右側而非 showMessage: 幀數與縮放倍率要一直看得到, 不能被其他
        # 訊息蓋掉。影片播放時每幀更新, 只是改 QLabel 文字, 成本可忽略
        self.frame_label = QLabel("")
        self.statusbar.addPermanentWidget(self.frame_label)
        self.zoom_label = QLabel("")
        self.statusbar.addPermanentWidget(self.zoom_label)

        # 中央 Widget
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.main_layout = QVBoxLayout(self.central_widget)

        self.image_widget = ImageWidget(self.app_state)
        self.main_layout.addWidget(self.image_widget)

        # 工具列
        self.toolbar = QToolBar()
        self.addToolBar(Qt.ToolBarArea.BottomToolBarArea, self.toolbar)

        # Auto Save 只放在 Ai 選單裡緊鄰 Auto Detect, 工具列不重複擺放
        self.toolbar.addAction(self.auto_detect_action)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.save_action)

        # 播放控制
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.play_state = PlayState.STOP

        self.play_pause_action = QAction("", self)
        self.play_pause_action.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        )
        self.play_pause_action.triggered.connect(self.toggle_play_pause)
        self.toolbar.addAction(self.play_pause_action)
        self.refresh_interval = 30

        self.progress_bar = QSlider(Qt.Orientation.Horizontal)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.progress_bar.valueChanged.connect(self.set_media_position)
        self.toolbar.addWidget(self.progress_bar)

        self.speed_control = QComboBox()
        self.speed_control.addItem("0.5x", 0.5)
        self.speed_control.addItem("1.0x", 1.0)
        self.speed_control.addItem("1.5x", 1.5)
        self.speed_control.addItem("2.0x", 2.0)
        self.speed_control.setCurrentIndex(1)  # 預設為 1.0x
        self.speed_control.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.speed_control.currentIndexChanged.connect(self.set_playback_speed)
        self.toolbar.addWidget(self.speed_control)

        self.play_pause_action.setEnabled(False)
        self.progress_bar.setEnabled(False)
        self.speed_control.setEnabled(False)
        # ^播放控制

        # Drawing Mode Toolbar
        self.drawing_toolbar = QToolBar("Drawing Tools")
        self.addToolBar(Qt.ToolBarArea.LeftToolBarArea, self.drawing_toolbar)
        self.drawing_mode_group = QActionGroup(self)
        self.drawing_mode_group.setExclusive(True)

        # 選取模式（預設）
        self.select_mode_action = QAction("Select", self)
        self.select_mode_action.setCheckable(True)
        self.select_mode_action.setChecked(True)
        self.select_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.SELECT)
        )
        self.drawing_toolbar.addAction(self.select_mode_action)
        self.drawing_mode_group.addAction(self.select_mode_action)

        self.bbox_mode_action = QAction("BBox", self)
        self.bbox_mode_action.setCheckable(True)
        self.bbox_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.BBOX)
        )
        self.drawing_toolbar.addAction(self.bbox_mode_action)
        self.drawing_mode_group.addAction(self.bbox_mode_action)

        # Mask 工具 (Draw / Erase / Fill)，由 cfg.enable_mask_tools 控制
        self.draw_mode_action = QAction("Draw", self)
        self.draw_mode_action.setCheckable(True)
        self.draw_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.MASK_DRAW)
        )

        self.erase_mode_action = QAction("Erase", self)
        self.erase_mode_action.setCheckable(True)
        self.erase_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.MASK_ERASE)
        )

        self.fill_mode_action = QAction("Fill", self)
        self.fill_mode_action.setCheckable(True)
        self.fill_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.MASK_FILL)
        )

        if cfg.enable_mask_tools:
            self.drawing_toolbar.addAction(self.draw_mode_action)
            self.drawing_mode_group.addAction(self.draw_mode_action)
            self.drawing_toolbar.addAction(self.erase_mode_action)
            self.drawing_mode_group.addAction(self.erase_mode_action)
            self.drawing_toolbar.addAction(self.fill_mode_action)
            self.drawing_mode_group.addAction(self.fill_mode_action)

        self.polygon_mode_action = QAction("Polygon", self)
        self.polygon_mode_action.setCheckable(True)
        self.polygon_mode_action.triggered.connect(
            lambda: self.image_widget.set_drawing_mode(DrawingMode.POLYGON)
        )
        self.drawing_toolbar.addAction(self.polygon_mode_action)
        self.drawing_mode_group.addAction(self.polygon_mode_action)

        if cfg.enable_mask_tools:
            self.drawing_toolbar.addSeparator()
            self.brush_size_slider = QSlider(Qt.Orientation.Vertical)
            self.brush_size_slider.setRange(1, 100)
            self.brush_size_slider.setValue(20)
            self.brush_size_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.brush_size_slider.valueChanged.connect(self.image_widget.set_brush_size)
            self.drawing_toolbar.addWidget(QLabel("Brush Size"))
            self.drawing_toolbar.addWidget(self.brush_size_slider)
        # ^Drawing Mode Toolbar

        # 退出
        self.quit_action = QAction("Quit", self)
        self.quit_action.setToolTip(
            "關閉程式 (快捷鍵 Q); 離開前會存下手動標註過的內容與目前的資料夾位置"
        )
        self.quit_action.triggered.connect(self.close)

        # 偵測
        self.detect_action = QAction("Detect", self)
        self.detect_action.setToolTip(
            "對目前影像跑一次偵測 (快捷鍵 D)。結果會整批取代畫面上的標註,\n"
            "但偵測前會先記一步, 誤按可用 Undo 還原"
        )
        self.detect_action.triggered.connect(self.manual_detect)

        # 主選單
        self.menu = self.menuBar()
        self.file_menu = self.menu.addMenu("File")
        self.edit_menu = self.menu.addMenu("Edit")
        self.label_menu = self.menu.addMenu("Label")
        self.ai_menu = self.menu.addMenu("Ai")
        self.train_menu = self.menu.addMenu("Train")
        self.view_menu = self.menu.addMenu("View")
        # self.help_menu = self.menu.addMenu("&Help")

        # 目前使用的模型常駐在選單列右側: 這塊本來就是空的, 而且不會被 statusbar
        # 的暫時訊息蓋掉。路徑可能很長會把選單擠掉, 因此只顯示檔名, 完整路徑放 tooltip
        self.model_label = QLabel("")
        self.model_label.setStyleSheet("color: gray; padding-right: 8px;")
        self.menu.setCornerWidget(self.model_label, Qt.Corner.TopRightCorner)

        # View mode actions
        self.view_action_group = QActionGroup(self)
        self.view_action_group.setExclusive(True)

        self.view_all_action = QAction("Show All", self)
        self.view_all_action.setToolTip("bbox 與 segmentation 全部畫出來")
        self.view_all_action.setCheckable(True)
        self.view_all_action.setChecked(True)
        self.view_all_action.triggered.connect(
            lambda: self.image_widget.set_view_mode(ViewMode.ALL)
        )
        self.view_action_group.addAction(self.view_all_action)

        self.view_bbox_action = QAction("Show BBox Only", self)
        self.view_bbox_action.setToolTip(
            "只畫 bbox, 暫時把 segmentation 藏起來 (只影響顯示, 不會刪掉標註)"
        )
        self.view_bbox_action.setCheckable(True)
        self.view_bbox_action.triggered.connect(
            lambda: self.image_widget.set_view_mode(ViewMode.BBOX)
        )
        self.view_action_group.addAction(self.view_bbox_action)

        self.view_seg_action = QAction("Show Seg Only", self)
        self.view_seg_action.setToolTip(
            "只畫 segmentation 的 polygon, 暫時把 bbox 藏起來 (只影響顯示)"
        )
        self.view_seg_action.setCheckable(True)
        self.view_seg_action.triggered.connect(
            lambda: self.image_widget.set_view_mode(ViewMode.SEG)
        )
        self.view_action_group.addAction(self.view_seg_action)

        self.view_menu.addAction(self.view_all_action)
        self.view_menu.addAction(self.view_bbox_action)
        self.view_menu.addAction(self.view_seg_action)

        self.convert_voc_yolo_action = QAction("VOC to YOLO", self)
        self.convert_voc_yolo_action.setToolTip(
            "把標好的 VOC .xml 轉成 YOLO .txt, 並依 train / val 比例整理成\n"
            "dataset 資料夾與 data.yaml (訓練前的準備步驟)"
        )
        self.convert_voc_yolo_action.triggered.connect(self.convert_voc_to_yolo)

        self.train_yolo_action = QAction("Train YOLO", self)
        self.train_yolo_action.setToolTip(
            "用上面轉好的 dataset 訓練 YOLO 模型 (ultralytics); 開啟後可設 epoch 等參數"
        )
        self.train_yolo_action.triggered.connect(self.train_yolo)

        self.train_menu.addAction(self.convert_voc_yolo_action)
        self.train_menu.addAction(self.train_yolo_action)

        self.open_file_by_index_action = QAction("Open File by Index", self)
        self.open_file_by_index_action.setToolTip(
            "輸入編號直接跳到資料夾裡的第幾個檔 (從 1 起算), 免得用翻頁鍵一路按過去"
        )
        self.open_file_by_index_action.triggered.connect(self.open_file_by_index)

        self.file_menu.addAction(self.open_folder_action)
        self.file_menu.addAction(self.open_file_by_index_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.save_action)
        # Auto Save 已移至 Ai 選單, 緊接 Auto Detect 之下
        if cfg.enable_mask_tools:
            self.file_menu.addAction(self.save_mask_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.delete_pair_action)
        self.file_menu.addSeparator()
        self.file_menu.addAction(self.quit_action)

        self.edit_menu.addAction(self.undo_action)
        self.edit_menu.addAction(self.redo_action)

        # 變更標籤
        self.edit_label_action = QAction("Edit Label", self)
        self.edit_label_action.setToolTip(
            "改選取標註的類別名稱 (快捷鍵 L); 沒選任何標註時, 等於設定下一個框要用的名稱"
        )
        self.edit_label_action.triggered.connect(self.promptInputLabel)

        # 標註儲存模式設定 (整張圖 / Cropped)
        self.label_mode_action = QAction("Label Mode…", self)
        self.label_mode_action.setToolTip(
            "設定存檔方式: 整張圖 (連沒框的也存, 當背景樣本) 或 Cropped\n"
            "(只把有框的區域裁成小圖); 對話框裡有詳細說明與裁切參數"
        )
        self.label_mode_action.triggered.connect(self.open_label_mode)

        self.label_menu.addAction(self.edit_label_action)
        self.label_menu.addSeparator()
        self.label_menu.addAction(self.label_mode_action)

        # Model selection radio group
        self.model_action_group = QActionGroup(self)
        self.model_action_group.setExclusive(True)

        self.use_yolo_action = QAction("Use YOLO", self)
        self.use_yolo_action.setToolTip(
            "偵測改用 YOLO; 選下去會立刻載入模型, 載入期間 UI 會凍結幾秒"
        )
        self.use_yolo_action.setCheckable(True)
        self.use_yolo_action.triggered.connect(
            lambda: self._set_model(ModelType.YOLO)
        )
        self.model_action_group.addAction(self.use_yolo_action)

        self.use_sam_action = QAction("Use SAM3", self)
        self.use_sam_action.setToolTip(
            "偵測改用 SAM3 (吃文字提示的分割模型, 適合訓練前先粗標);\n"
            "選下去會立刻載入模型, 載入期間 UI 會凍結幾秒"
        )
        self.use_sam_action.setCheckable(True)
        self.use_sam_action.triggered.connect(
            lambda: self._set_model(ModelType.SAM3)
        )
        self.model_action_group.addAction(self.use_sam_action)

        self.ai_menu.addAction(self.use_yolo_action)
        if cfg.enable_sam3:
            self.ai_menu.addAction(self.use_sam_action)
        self.ai_menu.addSeparator()

        self.set_yolo_model_action = QAction("Set YOLO Model", self)
        self.set_yolo_model_action.setToolTip(
            "選 YOLO 權重 (.pt) 與 confidence、輸出模式 (bbox / polygon) 等參數;\n"
            "填官方權重名稱而檔案不在時會自動下載"
        )
        self.set_yolo_model_action.triggered.connect(self.set_yolo_model)

        self.set_sam3_model_action = QAction("Set SAM3 Model", self)
        self.set_sam3_model_action.setToolTip(
            "選 SAM3 權重 (.pt) 與 confidence、輸出模式、polygon tolerance,\n"
            "以及要偵測哪些物件的 text prompts"
        )
        self.set_sam3_model_action.triggered.connect(self.set_sam3_model)

        self.ai_menu.addAction(self.set_yolo_model_action)
        if cfg.enable_sam3:
            self.ai_menu.addAction(self.set_sam3_model_action)
        self.ai_menu.addSeparator()
        self.ai_menu.addAction(self.detect_action)
        # 分隔線: 手動 Detect 與「Auto Detect + 依附其上的 Auto Save」分屬兩組
        self.ai_menu.addSeparator()
        self.ai_menu.addAction(self.auto_detect_action)
        self.ai_menu.addAction(self.auto_save_action)
        self.ai_menu.addSeparator()

        self.categorize_media_action = QAction("Categorize Media", self)
        self.categorize_media_action.setToolTip(
            "先用模型掃過整個資料夾, 依偵測到的類別決定每個圖片/影片的分類\n"
            "(沒偵測到的歸 not_detected); 用來預先篩素材\n"
            "輸出方式預設只產生 CSV / SQLite 索引檔, 不動原始檔案;\n"
            "也可選搬到同名子資料夾, 但那是搬移不是複製, 無法還原"
        )
        self.categorize_media_action.triggered.connect(self.categorize_media)
        self.ai_menu.addAction(self.categorize_media_action)

        # Store model paths only (lazy load on first inference)
        # Verify model files exist before assigning
        missing_models = []
        if cfg.enable_sam3 and settings.models.sam3_model_path:
            if Path(settings.models.sam3_model_path).is_file():
                inferencer.sam_model_path = settings.models.sam3_model_path
            else:
                missing_models.append(f"SAM3: {settings.models.sam3_model_path}")
        if settings.models.model_path:
            if Path(settings.models.model_path).is_file():
                inferencer.model_path = settings.models.model_path
            elif re.match(r"^yolo\d+\w*\.pt$", settings.models.model_path):
                # 預設 YOLO 模型名稱，ultralytics 會自動下載，不需警示
                inferencer.model_path = settings.models.model_path
            else:
                missing_models.append(f"YOLO: {settings.models.model_path}")
        if missing_models:
            QMessageBox.warning(
                self,
                "Model Not Found",
                "以下模型檔案不存在:\n" + "\n".join(missing_models),
            )
        # Fallback: 沒有任何 YOLO 模型時，使用預設模型（ultralytics 會自動下載）
        if not inferencer.model_path:
            inferencer.model_path = "yolo26s.pt"
            settings.models.model_path = "yolo26s.pt"
        # Restore last active model from settings, fallback to priority logic.
        # 注意: 只還原 active_model_type, 不主動開啟 auto_detect。auto_detect 預設關閉
        # (與 auto_save 一致), 避免工具列打勾卻因模型尚未載入而不偵測, 造成誤解。
        if cfg.enable_sam3 and settings.models.active_model == ModelType.SAM3 and inferencer.sam_model_path:
            inferencer.active_model_type = ModelType.SAM3
        elif settings.models.active_model == ModelType.YOLO and inferencer.model_path:
            inferencer.active_model_type = ModelType.YOLO
        elif inferencer.model_path:
            inferencer.active_model_type = ModelType.YOLO
        elif cfg.enable_sam3 and inferencer.sam_model_path:
            inferencer.active_model_type = ModelType.SAM3

        try:
            with open("cfg/system.yaml", "r", encoding="utf-8") as f:
                config = yaml.load(f)
            yaml_labels = config.get("labels", {})
            if yaml_labels:
                self.app_state.preset_labels = {
                    str(key): value
                    for key, value in yaml_labels.items()
                    if isinstance(key, (int, str))
                }
            self.app_state.last_used_label = config.get("default_label", "object")

        except FileNotFoundError:
            QMessageBox.warning(self, "Warning", "config/cfg.yaml not found.")
        except Exception as e:
            QMessageBox.warning(self, "Warning", f"Error parsing config/cfg.yaml: {e}")

        # Register callbacks
        self.app_state.register_callback(
            "auto_save_changed", self._on_auto_save_changed
        )
        self.app_state.register_callback(
            "auto_detect_changed", self._on_auto_detect_changed
        )
        self.app_state.register_callback("status_message", self.statusbar.showMessage)

        # Multi-digit label key input timer
        self._label_key_timer = QTimer(self)
        self._label_key_timer.setSingleShot(True)
        self._label_key_timer.setInterval(int(cfg.label_key_timeout * 1000))
        self._label_key_timer.timeout.connect(self._on_label_key_timeout)

        # Set image widget callbacks
        self.image_widget.set_callbacks(
            on_mouse_press=self.cbMousePress,
            on_wheel_event=self.cbWheelEvent,
            on_view_changed=self.cbViewChanged,
            on_video_loaded=self.cbVideoLoaded,
            on_image_loaded=self.cbImageLoaded,
        )

        # QMenu 預設不顯示 tooltip, 需逐一開啟。
        # 未設過 tooltip 的項目不會冒框 (QMenu 讀的是原始欄位, 不是會回退成文字的 getter),
        # 所以只有真正加了說明的項目才看得到小框
        for menu in (
            self.file_menu,
            self.edit_menu,
            self.label_menu,
            self.ai_menu,
            self.train_menu,
            self.view_menu,
        ):
            menu.setToolTipsVisible(True)

        # Sync initial UI state with app_state
        self._sync_ui_state()

        # 還原上次資料夾並載入第一個檔; 必須在 set_callbacks 之後執行,
        # 否則首個檔的 cbVideoLoaded/cbImageLoaded 不會觸發,
        # 進度條 range 會停在初始 (0, 100) 造成一播放就跳到最後
        self.choose_folder(
            settings.file_system.folder_path, settings.file_system.file_index
        )

    def _sync_ui_state(self):
        """Sync UI components with app_state."""
        self.auto_save_action.setChecked(self.app_state.auto_save)
        self.auto_save_action.setEnabled(self.app_state.auto_detect)
        self.auto_detect_action.setChecked(self.app_state.auto_detect)
        if inferencer.active_model_type == ModelType.YOLO:
            self.use_yolo_action.setChecked(True)
        elif inferencer.active_model_type == ModelType.SAM3:
            self.use_sam_action.setChecked(True)
        self._update_model_label()

    def _update_model_label(self):
        """更新選單列右側的模型顯示。

        顯示「類型: 檔名」, 完整路徑放 tooltip。檔案存在時 tooltip 給絕對路徑,
        不存在時原樣顯示設定值 (例如只填 `yolo26s.pt` 讓 ultralytics 去下載)。
        """
        model_type = inferencer.active_model_type
        if model_type == ModelType.YOLO:
            model_path = inferencer.model_path or ""
        elif model_type == ModelType.SAM3:
            model_path = inferencer.sam_model_path or ""
        else:
            model_path = ""

        if not model_path:
            self.model_label.setText("Model: 未選擇")
            self.model_label.setToolTip("尚未選擇模型, 請從 Ai 選單挑一個")
            return

        path = Path(model_path)
        self.model_label.setText(f"{model_type.upper()}: {path.name}")
        self.model_label.setToolTip(
            str(path.resolve()) if path.is_file() else model_path
        )

    def _on_auto_save_changed(self, enabled: bool):
        """Callback when auto save state changes."""
        self.auto_save_action.setChecked(enabled)

    def _on_auto_detect_changed(self, enabled: bool):
        """Callback when auto detect state changes."""
        self.auto_detect_action.setChecked(enabled)
        # Auto Save 只在 Auto Detect 開啟時可選 (關閉時 app_state 已一併關掉它)
        self.auto_save_action.setEnabled(enabled)
        if enabled:
            # 走與按 Detect 相同的流程: 模型未載入時先載入 (主執行緒同步) 再偵測當前影格,
            # 避免「已勾選卻不偵測」。之後播放/切換影格時 cbImageLoaded 會自動偵測。
            self.manual_detect()

    def _set_model(self, model_type: str, model_path: str = None):
        """Set active model and sync UI. 若模型尚未載入則觸發背景載入。"""
        inferencer.set_active_model(model_type, model_path)
        if model_type == ModelType.YOLO:
            self.use_yolo_action.setChecked(True)
        elif model_type == ModelType.SAM3:
            self.use_sam_action.setChecked(True)
        settings.models.active_model = model_type
        save_settings()
        self._update_model_label()
        # 背景預載模型
        self._load_model(model_type)

    def _load_model(self, model_type: str, detect_after: bool = False):
        """載入模型 (主執行緒同步)。

        原本用背景 QThread 載入以免凍結 UI, 但在子執行緒「首次 import ultralytics /
        建立模型」會在 Windows 觸發 native crash (重型原生套件的 DLL / Qt 初始化必須
        在主執行緒), 表現為按 Detect 後程式無聲跳出。改為主執行緒同步載入: 載入期間
        UI 僅短暫凍結數秒, 遠優於無聲崩潰。
        """
        if inferencer.is_loaded(model_type):
            if detect_after:
                self._run_detect()
            return
        if inferencer.is_loading:
            return
        self._detect_after_load = detect_after
        # 判斷是否需要下載
        model_path = (
            inferencer.model_path if model_type == ModelType.YOLO
            else inferencer.sam_model_path
        ) or ""
        if model_path and not Path(model_path).is_file():
            self.statusbar.showMessage(f"正在下載並載入模型: {Path(model_path).name} ...")
        else:
            self.statusbar.showMessage(f"正在載入模型: {Path(model_path).name} ...")
        QApplication.processEvents()  # 先把上面的狀態訊息畫出來, 再進入阻塞式載入

        try:
            ok = inferencer.ensure_loaded(model_type)
        except Exception as e:
            log.e(f"模型載入錯誤: {e}")
            ok = False
        self._on_model_loaded(ok, "模型載入完成" if ok else "模型載入失敗")

    def _on_model_loaded(self, success: bool, message: str):
        """模型載入完成的回呼"""
        self.statusbar.showMessage(message)
        if success and self._detect_after_load:
            self._detect_after_load = False
            self._run_detect()

    def _run_detect(self):
        """執行偵測並更新 statusbar"""
        # runInference 會把 bboxes / polygons 整批換掉, 誤按 D 會蓋掉手工標註,
        # 所以偵測前先記一步 undo
        self.image_widget.pushHistory()
        self.image_widget.runInference()
        nb = len(self.image_widget.bboxes) + len(self.image_widget.polygons)
        self.statusbar.showMessage(f"Detect ({inferencer.active_model_type}): {nb} annotations")

    def manual_detect(self):
        """手動偵測，提供狀態回饋。模型未載入時觸發載入，載入完成後自動偵測。"""
        if inferencer.active_model_type == ModelType.NONE:
            self.statusbar.showMessage("Detect: no model selected (use Ai menu)")
            return
        if not file_h.current_image_path():
            self.statusbar.showMessage("Detect: no image loaded")
            return
        if inferencer.is_loading:
            self.statusbar.showMessage("模型載入中，請稍候...")
            return
        if not inferencer.is_loaded(inferencer.active_model_type):
            # 模型尚未載入，載入後自動偵測
            self._load_model(inferencer.active_model_type, detect_after=True)
            return
        self._run_detect()

    def resetStates(self):
        g_param.auto_save_counter = 0
        # timer 不停的話, play_state 已是 STOP 但 timer 仍以每幀間隔持續空轉
        self.timer.stop()
        self.play_state = PlayState.STOP
        self.image_widget.clearBboxes()

    def set_yolo_model(self):
        """開啟 Set YOLO Model 對話框"""
        dialog = SetYoloModelDialog(self)
        if dialog.exec():
            self._set_model(ModelType.YOLO, settings.models.model_path)
            save_settings()

    def set_sam3_model(self):
        """開啟 Set SAM3 Model 對話框（含 output mode、tolerance、text prompts）"""
        dialog = SetSam3ModelDialog(self)
        if dialog.exec():
            self._set_model(ModelType.SAM3, settings.models.sam3_model_path)
            save_settings()

    def cycle_view_mode(self):
        """Cycle view mode: ALL -> BBOX -> SEG -> ALL"""
        current = self.image_widget.view_mode
        if current == ViewMode.ALL:
            self.image_widget.set_view_mode(ViewMode.BBOX)
            self.view_bbox_action.setChecked(True)
        elif current == ViewMode.BBOX:
            self.image_widget.set_view_mode(ViewMode.SEG)
            self.view_seg_action.setChecked(True)
        else:
            self.image_widget.set_view_mode(ViewMode.ALL)
            self.view_all_action.setChecked(True)
        self.statusbar.showMessage(f"View mode: {self.image_widget.view_mode}")

    def open_file_by_index(self):
        self.resetStates()
        if not file_h.folder_path:
            QMessageBox.warning(self, "Warning", "No folder opened.")
            return

        if not file_h.image_files:
            # QMessageBox.warning(self, "Warning", "No files in the folder.")
            self.statusbar.showMessage("No files in the folder")
            return

        num_files = len(file_h.image_files)
        index, ok = QInputDialog.getInt(
            self,
            "Open File by Index",
            f"Enter file index (1-{num_files}):",
            1,  # 預設值
            1,  # 最小值
            num_files,  # 最大值
        )

        if ok:
            file_h.current_index = index - 1
            self.image_widget.load_image(file_h.current_image_path())
            self.statusbar.showMessage(
                f"[{file_h.current_index + 1} / {len(file_h.image_files)}] "
                f"Image: {file_h.current_image_path()}"
            )

    def open_folder(self):
        """
        用pyqt瀏覽並選定資料夾。
        起始目錄以目前開啟的資料夾為準; 若未設定或不存在, 則退回專案根目錄。
        """
        current = settings.file_system.folder_path
        # 目前資料夾存在才當起點, 否則用專案根目錄 (app 由根目錄啟動, cwd 即根目錄)
        start_dir = current if current and Path(current).is_dir() else str(Path.cwd())
        folder_path = QFileDialog.getExistingDirectory(self, "Open Folder", start_dir)  # PyQt6
        if not folder_path:  # 使用者取消, 保留原本設定不覆寫
            return
        self.choose_folder(folder_path)
        settings.file_system.folder_path = folder_path
        settings.file_system.file_index = 0

    def choose_folder(self, folder_path: str, file_index: int = 0):
        """
        開啟資料夾的檔案
        """
        if folder_path and Path(folder_path).is_dir():
            file_h.load_folder(folder_path)
            if file_h.image_files:
                file_h.current_index = min(file_index, len(file_h.image_files) - 1)
                self.image_widget.load_image(file_h.current_image_path())
                self.statusbar.showMessage(
                    f"[{file_h.current_index + 1} / {len(file_h.image_files)}] "
                    f"Opened folder: {folder_path} "
                )
            else:
                # QMessageBox.information(self, "Info", "No files in the folder.")
                self.statusbar.showMessage(f"No files in the folder `{folder_path}`")
        else:
            self.statusbar.showMessage(f"Invalid folder path `{folder_path}`")

    def show_image(self, cmd: str):
        """show下一個影像或影片, 如有自動記錄則要先儲存之前的labels

        Args:
            cmd: ShowImageCmd 的其中一個 (next / prev / first / last)
        """
        if self.app_state.auto_save or g_param.user_labeling:
            self.saveImgAndLabels()

        # 已經在第一張 / 最後一張時 file_h 不會換檔, 這裡必須原地返回。
        # 不能往下做 resetStates(): 它會 clearBboxes() 把畫面上的標註與 undo 歷史
        # 清掉, 而負責重讀 XML 的 load_image() 只在換檔成功時才會執行 —— 於是目前
        # 這張的框就這樣消失了。auto_save 開著的話, 下一次按鍵還會把空的標註覆寫
        # 回 XML, 連檔案裡的標註都一起沒了。
        if not file_h.show_image(cmd):
            if not file_h.image_files:
                self.statusbar.showMessage("沒有可顯示的檔案")
            elif cmd in (ShowImageCmd.NEXT, ShowImageCmd.LAST):
                self.statusbar.showMessage(
                    f"已經是最後一張 [{file_h.current_index + 1} / {len(file_h.image_files)}]"
                )
            else:
                self.statusbar.showMessage(
                    f"已經是第一張 [{file_h.current_index + 1} / {len(file_h.image_files)}]"
                )
            return

        self.resetStates()
        self.image_widget.load_image(file_h.current_image_path())
        self.statusbar.showMessage(
            f"[{file_h.current_index + 1} / {len(file_h.image_files)}] "
            f"Image: {file_h.current_image_path()}"
        )
        settings.file_system.file_index = file_h.current_index
        save_settings()

    def update_frame(self):
        if self.play_state == PlayState.PLAY and self.image_widget.cap:
            ret, self.image_widget.cv_img = self.image_widget.cap.read()
            self.image_widget.clearBboxes()
            if not ret:
                self.timer.stop()
                self.play_state = PlayState.STOP
                icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
                self.play_pause_action.setIcon(icon)
                return

            height, width, channel = self.image_widget.cv_img.shape
            bytesPerLine = 3 * width
            qImg = QImage(
                self.image_widget.cv_img.data,
                width,
                height,
                bytesPerLine,
                QImage.Format.Format_RGB888,
            ).rgbSwapped()
            self.image_widget.pixmap = QPixmap.fromImage(qImg)

            if self.app_state.auto_detect:
                self.image_widget.runInference()
            else:
                self.image_widget.update()

            position = self.image_widget.cap.get(cv2.CAP_PROP_POS_MSEC)
            self.progress_bar.blockSignals(True)  # 暫時阻止信號傳遞
            self.progress_bar.setValue(int(position))
            self.progress_bar.blockSignals(False)  # 恢復信號傳遞
            self._update_frame_label()

            # 自動儲存邏輯
            if self.app_state.auto_save and cfg.auto_save_per_second > 0:
                g_param.auto_save_counter += 1
                if (
                    g_param.auto_save_counter
                    >= cfg.auto_save_per_second * self.image_widget.fps
                ):
                    self.saveImgAndLabels()
                    g_param.auto_save_counter = 0

    def open_label_mode(self):
        """開啟 Label Mode 對話框，設定標註儲存模式 (整張圖 / Cropped) 與裁切參數"""
        dialog = LabelModeDialog(self)
        if dialog.exec():
            mode = settings.label.save_mode
            self.statusbar.showMessage(
                f"Label 儲存模式：{'Cropped 裁切' if mode == 'cropped' else '整張圖'}"
            )

    def saveImgAndLabels(self):
        """
        儲存標記, 注意就算沒有bbox也是要儲存, 表示有處理過, 也能讓trainer知道這是在訓練背景

        Cropped 模式改走 _saveCropped: 只裁切有框的區域, 沒框則不儲存
        """
        current_path = file_h.current_image_path()
        if not current_path:
            return
        if settings.label.save_mode == "cropped":
            self._saveCropped(current_path)
            return
        self._saveFullImage(current_path)

    def _saveFullImage(self, current_path: str):
        """整張圖模式儲存：把原圖 (或影片當前幀) 放進 save_folder, 並寫出對應 VOC XML。

        save_folder 若是絕對路徑, Path() 會忽略前面的 folder_path, 因此輸出資料夾
        可能正好就是目前開啟的資料夾 (例如直接開 output 回頭改標籤)。此時來源與目的
        是同一個檔案, 複製會失敗, 只需原地覆寫 XML。

        Args:
            current_path: 目前影像或影片的路徑
        """
        out_dir = Path(file_h.folder_path, cfg.save_folder)
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            log.e(f"建立輸出資料夾失敗 ({out_dir}): {e}")
            self.statusbar.showMessage("無法建立輸出資料夾，請查看 log")
            return
        # Save BBox annotations (XML)
        if self.image_widget.file_type == FileType.VIDEO:
            # 儲存影片當前幀
            frame = self.image_widget.pixmap.toImage()  # 從 pixmap 取得
            pure_name = Path(current_path).stem
            frame_number = int(self.image_widget.cap.get(cv2.CAP_PROP_POS_FRAMES))
            frame_filename = f"{pure_name}_frame{frame_number}.jpg"
            save_path = (out_dir / frame_filename).as_posix()
            if not frame.save(save_path):
                log.e(f"寫入影片幀失敗: {save_path}")
                self.statusbar.showMessage("影像儲存失敗，請查看 log")
                return
        else:
            # 搬移圖片; 來源與目的同檔時跳過複製 (shutil.copy 會拋 SameFileError),
            # 後面照樣覆寫 XML, 等同原地更新標註
            file_name = Path(current_path).name
            save_path = (out_dir / file_name).as_posix()
            if is_same_path(current_path, save_path):
                log.i(f"來源與輸出為同一檔案, 僅更新標註: {save_path}")
            else:
                try:
                    shutil.copy(current_path, save_path)
                except Exception as e:
                    log.e(f"複製圖片失敗 ({save_path}): {e}")
                    self.statusbar.showMessage("圖片儲存失敗，請查看 log")
                    return

        # 儲存xml
        xml_path = getXmlPath(save_path)
        bboxes = self.image_widget.bboxes
        polygons = self.image_widget.polygons
        try:
            xml_content = file_h.generate_voc_xml(bboxes, save_path, polygons)
            with open(xml_path, "w", encoding="utf-8") as f:
                f.write(xml_content)
        except Exception as e:
            log.e(f"寫入標註失敗 ({xml_path}): {e}")
            self.statusbar.showMessage("標註儲存失敗，請查看 log")
            return
        g_param.user_labeling = False
        status_message = f"Annotations saved to {xml_path}"
        self.statusbar.showMessage(status_message)

    def _saveCropped(self, current_path: str):
        """Cropped 模式儲存：只裁切有框 (bbox/polygon) 的區域，各自存成小圖 + VOC XML。

        沒有任何框則不儲存 (與整張圖模式會存背景不同)。裁切參數取自 settings.label。

        Args:
            current_path: 目前影像的路徑
        """
        iw = self.image_widget
        if iw.cv_img is None:
            return

        bboxes = iw.bboxes
        polygons = iw.polygons
        if not bboxes and not polygons:
            self.statusbar.showMessage("Cropped: 目前畫面無標註，未儲存")
            return

        img = iw.cv_img
        img_h, img_w = img.shape[:2]
        mode = settings.label.crop_size_mode or CROP_MODE_FIXED
        padding = settings.label.crop_padding_px or 0
        fixed = settings.label.crop_fixed_size or 640

        tasks = compute_crops(img_w, img_h, bboxes, polygons, mode, padding, fixed)
        if not tasks:
            self.statusbar.showMessage("Cropped: 無可裁切的標註")
            return

        out_dir = Path(file_h.folder_path, cfg.save_folder)
        # Cropped 每次都產生新檔名 (_cropN), 若輸出資料夾就是目前資料夾, 會把裁切過的圖
        # 再裁一次 (a_crop0 → a_crop0_crop0) 無限疊加, 因此直接擋掉不存
        if is_same_path(out_dir, file_h.folder_path):
            self.statusbar.showMessage(
                "Cropped: 輸出資料夾與目前資料夾相同，請調整 save_folder 或改開其他資料夾"
            )
            return
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            log.e(f"建立輸出資料夾失敗 ({out_dir}): {e}")
            self.statusbar.showMessage("無法建立輸出資料夾，請查看 log")
            return

        # 檔名前綴：影片再加上 frame 編號，避免不同幀互相覆蓋
        stem = Path(current_path).stem
        if iw.file_type == FileType.VIDEO and iw.cap:
            frame_number = int(iw.cap.get(cv2.CAP_PROP_POS_FRAMES))
            stem = f"{stem}_frame{frame_number}"

        saved = 0
        for idx, task in enumerate(tasks):
            crop = img[task.y0:task.y1, task.x0:task.x1]
            if crop.size == 0:
                continue
            crop_path = out_dir / f"{stem}_crop{idx}.jpg"
            if not imwrite_unicode(crop_path, crop):
                log.e(f"寫入 cropped 圖片失敗: {crop_path}")
                continue
            # 先寫圖再產生 xml (generate_voc_xml 會讀圖取得尺寸)
            xml_path = getXmlPath(crop_path.as_posix())
            try:
                xml_content = file_h.generate_voc_xml(
                    task.bboxes, crop_path.as_posix(), task.polygons
                )
                with open(xml_path, "w", encoding="utf-8") as f:
                    f.write(xml_content)
            except Exception as e:
                log.e(f"寫入 cropped 標註失敗 ({xml_path}): {e}")
                continue
            saved += 1

        g_param.user_labeling = False
        self.statusbar.showMessage(f"Cropped 已儲存 {saved} 張至 {out_dir}")

    def saveMask(self):
        current_path = file_h.current_image_path()
        if not current_path:
            current_path = "./"

        if self.image_widget.mask_pixmap:
            mask_path = getMaskPath(current_path).as_posix()
            self.image_widget.mask_pixmap.save(mask_path, "PNG")
        self.statusbar.showMessage(f"Mask saved to {mask_path}")

    def toggle_play_pause(self):
        if self.image_widget.file_type != FileType.VIDEO:
            self.play_state = PlayState.STOP
            icon = self.style().standardIcon(
                QStyle.StandardPixmap.SP_TitleBarCloseButton
            )
            self.play_pause_action.setIcon(icon)
            return

        if self.play_state == PlayState.STOP:
            self.progress_bar.setValue(0)

        if self.play_state in [PlayState.STOP, PlayState.PAUSE]:
            # 播放前先儲存標籤資訊
            if self.app_state.auto_save or g_param.user_labeling:
                self.saveImgAndLabels()
            icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPause)
            self.play_pause_action.setIcon(icon)
            self.timer.start(self.refresh_interval)
            self.play_state = PlayState.PLAY
        else:
            icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
            self.play_pause_action.setIcon(icon)
            self.timer.stop()
            self.play_state = PlayState.PAUSE

    def set_media_position(self, position):
        # 設定影片播放位置 (以毫秒為單位), 並顯示該位置的 frame
        iw = self.image_widget
        if not iw.cap:
            return
        self.progress_bar.blockSignals(True)
        iw.cap.set(cv2.CAP_PROP_POS_MSEC, position)
        # 先接到區域變數: seek 超過尾端時 read 會回 (False, None), 直接寫進 iw.cv_img
        # 會把現有影像清掉, 讓後續流程誤以為影像載入失敗
        ret, frame = iw.cap.read()
        iw.clearBboxes()
        self.progress_bar.blockSignals(False)
        self.progress_bar.setValue(position)
        if ret:
            iw.cv_img = frame
            h, w, _ = iw.cv_img.shape
            qImg = QImage(
                iw.cv_img.data, w, h, 3 * w, QImage.Format.Format_RGB888
            ).rgbSwapped()
            iw.pixmap = QPixmap.fromImage(qImg)
        self._update_frame_label()
        iw.update()

    def _update_refresh_interval(self) -> None:
        """依影片 fps 與當前播放速度計算 QTimer 的每幀間隔(毫秒)"""
        fps = self.image_widget.fps or 30
        speed = self.speed_control.currentData() or 1.0
        # QTimer.start(interval) 的 interval 單位是毫秒(每幀間隔),
        # 每幀間隔 = 1000 / (fps * speed); 至少 1ms 避免 speed 過大時變成 0
        self.refresh_interval = max(1, round(1000 / (fps * speed)))

    def set_playback_speed(self, index: int) -> None:
        # 設定播放速度
        if self.image_widget.file_type != FileType.VIDEO:
            return
        self.timer.stop()
        self._update_refresh_interval()
        if self.play_state == PlayState.PLAY:
            self.timer.start(self.refresh_interval)  # 重新啟動定時器

    def updateFocusedAnnotation(self):
        """更新選取中的標籤名稱, 並記錄一步 undo

        實際的套用邏輯在 _applyLabelToSelection; 這一層只負責歷史, 免得在原本
        那一串 early return 裡每個分支都要各記一次。
        """
        iw = self.image_widget
        iw.pushHistory()
        self._applyLabelToSelection()
        # 點到空白處或標籤沒變時不留下空的 undo 步驟
        iw.dropHistoryIfUnchanged()

    def _applyLabelToSelection(self):
        """把 last_used_label 套用到選取中的 bbox 或 polygon（支援多選）"""
        iw = self.image_widget
        label = self.app_state.last_used_label

        # 多選：更新所有選取的項目
        if iw.select_type == "multi":
            for i in iw.selected_bbox_indices:
                if 0 <= i < len(iw.bboxes):
                    iw.bboxes[i].label = label
            for i in iw.selected_polygon_indices:
                if 0 <= i < len(iw.polygons):
                    iw.polygons[i].label = label
            iw.update()
            return

        # 單選
        if iw.select_type == "polygon" and 0 <= iw.idx_focus_polygon < len(iw.polygons):
            iw.polygons[iw.idx_focus_polygon].label = label
            iw.update()
            return
        if iw.select_type == "bbox" and 0 <= iw.idx_focus_bbox < len(iw.bboxes):
            iw.bboxes[iw.idx_focus_bbox].label = label
            iw.update()
            return

        # 非SELECT模式：更新focus的bbox或最後一個
        idx = (
            iw.idx_focus_bbox
            if 0 <= iw.idx_focus_bbox < len(iw.bboxes)
            else -1
        )
        if iw.bboxes:
            iw.bboxes[idx].label = label
            iw.update()

    def _format_label_hints(self, matches: list[tuple[str, str]]) -> str:
        """Format matching label candidates for status bar display."""
        return ", ".join(f"[{k}] {v}" for k, v in matches)

    def _handle_label_digit(self, digit: str):
        """Handle a digit key press for multi-digit label code input."""
        state = self.app_state
        buf = state.append_key_buffer(digit)

        if state.is_unique_prefix():
            # Exact match with no ambiguity — apply immediately
            self._label_key_timer.stop()
            self._apply_label_from_buffer()
        elif state.has_any_prefix_match():
            # Could still become a valid key — wait for more digits
            self._label_key_timer.start()
            hints = self._format_label_hints(state.get_prefix_matches())
            self.statusBar().showMessage(f"[{buf}] → {hints}")
        else:
            # No key starts with this buffer — discard
            self._label_key_timer.stop()
            self.statusBar().showMessage(f"[{buf}] — no match")
            state.clear_key_buffer()

    def _on_label_key_timeout(self):
        """Timer expired — resolve whatever is in the buffer."""
        self._apply_label_from_buffer()

    def _apply_label_from_buffer(self):
        """Resolve the key buffer to a label and apply it."""
        state = self.app_state
        buf = state.key_buffer
        label = state.resolve_key_buffer()
        if label:
            state.last_used_label = label
            self.updateFocusedAnnotation()
            self.statusBar().showMessage(f"Label: [{buf}] → {label}")
        else:
            self.statusBar().showMessage(f"Label key: [{buf}] — no match")

    def promptInputLabel(self):
        """彈出輸入框，讓使用者輸入標籤名稱（支援多選）"""
        iw = self.image_widget
        current_label = self.app_state.last_used_label

        # 取得目前選取物件的label作為預設值
        if iw.select_type == "multi":
            # 多選時取第一個選取項目的label
            if iw.selected_bbox_indices:
                first_idx = min(iw.selected_bbox_indices)
                if 0 <= first_idx < len(iw.bboxes):
                    current_label = iw.bboxes[first_idx].label
            elif iw.selected_polygon_indices:
                first_idx = min(iw.selected_polygon_indices)
                if 0 <= first_idx < len(iw.polygons):
                    current_label = iw.polygons[first_idx].label
        elif iw.select_type == "polygon" and 0 <= iw.idx_focus_polygon < len(iw.polygons):
            current_label = iw.polygons[iw.idx_focus_polygon].label
        elif iw.select_type == "bbox" and 0 <= iw.idx_focus_bbox < len(iw.bboxes):
            current_label = iw.bboxes[iw.idx_focus_bbox].label

        label, ok = QInputDialog.getText(
            self, "Input", "Edit current label name:", text=current_label
        )
        if ok and label.strip():
            self.app_state.set_last_used_label(label)
            self.updateFocusedAnnotation()

    def deletePairOfImgXml(self):
        """把目前的圖片與同名標註成對丟到資源回收筒, 刪除前先跳視窗確認。

        只處理目前開啟的資料夾, 不會去動 save_folder 裡的輸出。沒有同名 .xml 時只刪
        圖片 (畫錯的圖就算還沒存過標註也該能清掉)。影片不支援刪除: 一個影片是整批素材
        的來源, 且標註是存到 save_folder 的抽幀, 沒有「成對」可言。
        """
        current_path = file_h.current_image_path()
        if not current_path:
            self.statusbar.showMessage("Delete: 尚未載入影像")
            return
        if self.image_widget.file_type == FileType.VIDEO:
            self.statusbar.showMessage("Delete: 影片不支援刪除，請直接在檔案總管處理")
            return

        # 圖片一定刪, xml 與 mask 存在才列入
        targets = [Path(current_path)]
        xml_path = getXmlPath(current_path)
        has_xml = xml_path.is_file()
        if has_xml:
            targets.append(xml_path)
        mask_path = getMaskPath(current_path)
        if cfg.enable_mask_tools and mask_path.is_file():
            targets.append(mask_path)

        note = "" if has_xml else "\n\n此圖沒有對應的 .xml，只會刪除圖片。"
        reply = QMessageBox.question(
            self,
            "Delete Image & Label",
            "確定將以下檔案移到資源回收筒？\n\n"
            + "\n".join(f"  • {p.name}" for p in targets)
            + f"\n\n位置：{file_h.folder_path}{note}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            # 預設焦點落在 No, 避免順手按 Enter 就刪掉
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        try:
            send2trash([str(p) for p in targets])
        except Exception as e:
            log.e(f"移到資源回收筒失敗 ({current_path}): {e}")
            QMessageBox.warning(self, "Delete", "刪除失敗，請查看 log")
            return
        log.i(f"已刪除 {[p.name for p in targets]} 於 {file_h.folder_path}")

        # 標註已隨檔案消失, 必須清掉 user_labeling: 否則之後的換圖流程會觸發儲存,
        # 把畫面上這批舊的框寫進「下一張圖」的 XML
        g_param.user_labeling = False
        self.resetStates()
        file_h.drop_current()
        # 不走 self.show_image(): 它開頭會先儲存標註, 剛刪掉的檔案會被重新寫回來。
        # 清單空掉時 current_image_path() 回 None, load_image 會清空畫面
        next_path = file_h.current_image_path()
        self.image_widget.load_image(next_path)
        deleted = "、".join(p.name for p in targets)
        if next_path:
            settings.file_system.file_index = file_h.current_index
            save_settings()
            self.statusbar.showMessage(
                f"已刪除 {deleted} → "
                f"[{file_h.current_index + 1} / {len(file_h.image_files)}] "
                f"{Path(next_path).name}"
            )
        else:
            self.statusbar.showMessage(f"已刪除 {deleted}，資料夾已無可顯示的檔案")

    def undoAnnotation(self):
        """還原上一步標註變更, 並在狀態列回報結果"""
        if self.image_widget.undo():
            iw = self.image_widget
            self.statusbar.showMessage(
                f"已還原 → {len(iw.bboxes)} 個框 / {len(iw.polygons)} 個 polygon"
            )
        else:
            self.statusbar.showMessage("沒有可還原的步驟 (換檔後歷史會歸零)")

    def redoAnnotation(self):
        """重做被還原的標註變更, 並在狀態列回報結果"""
        if self.image_widget.redo():
            iw = self.image_widget
            self.statusbar.showMessage(
                f"已重做 → {len(iw.bboxes)} 個框 / {len(iw.polygons)} 個 polygon"
            )
        else:
            self.statusbar.showMessage("沒有可重做的步驟")

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_PageDown:
            self.show_image(ShowImageCmd.NEXT)
        elif event.key() == Qt.Key.Key_PageUp:
            self.show_image(ShowImageCmd.PREV)
        elif event.key() == Qt.Key.Key_Home:
            self.show_image(ShowImageCmd.FIRST)
        elif event.key() == Qt.Key.Key_End:
            self.show_image(ShowImageCmd.LAST)
        elif event.key() == Qt.Key.Key_Right:
            self.set_media_position(self.progress_bar.value() + 3000)
        elif event.key() == Qt.Key.Key_Left:
            self.set_media_position(self.progress_bar.value() - 3000)
        elif event.key() == Qt.Key.Key_Q:
            self.close()
        elif event.key() == Qt.Key.Key_S:
            self.saveImgAndLabels()
        elif event.key() == Qt.Key.Key_A:
            self.app_state.toggle_auto_save()
        elif event.key() == Qt.Key.Key_D:
            self.manual_detect()
        elif event.key() == Qt.Key.Key_F:
            self.image_widget.fitView()
        elif event.key() == Qt.Key.Key_Delete:
            # SELECT模式下先嘗試刪除選取的標註
            if self.image_widget.drawing_mode == DrawingMode.SELECT:
                if self.image_widget.deleteSelectedAnnotation():
                    self.statusbar.showMessage("已刪除選取的標註")
                    return
            # Delete 只負責標註; 刪圖片與 xml 是 Ctrl+Delete (delete_pair_action),
            # 分開才不會想刪一個框卻誤刪整張圖
        elif event.key() == Qt.Key.Key_Space:
            self.toggle_play_pause()
        elif event.key() == Qt.Key.Key_L:
            self.promptInputLabel()
        elif event.key() == Qt.Key.Key_P:
            self.polygon_mode_action.setChecked(True)
            self.image_widget.set_drawing_mode(DrawingMode.POLYGON)
        elif event.key() == Qt.Key.Key_V:
            self.select_mode_action.setChecked(True)
            self.image_widget.set_drawing_mode(DrawingMode.SELECT)
        elif event.key() == Qt.Key.Key_B:
            self.bbox_mode_action.setChecked(True)
            self.image_widget.set_drawing_mode(DrawingMode.BBOX)

        elif Qt.Key.Key_0 <= event.key() <= Qt.Key.Key_9:
            digit = str(event.key() - Qt.Key.Key_0)
            self._handle_label_digit(digit)

    def closeEvent(self, event):
        """
        關閉前需要儲存最後的標籤資訊, 並更新動態設定檔
        """
        if self.app_state.auto_save or g_param.user_labeling:
            self.saveImgAndLabels()
        save_settings()

    def convert_voc_to_yolo(self):
        """
        將 VOC XML 格式的標註檔案轉換為 YOLO TXT 標籤檔，
        並依 train/val 比例整理成 dataset 結構 + 產生 data.yaml
        """
        default_dir = str(Path(file_h.folder_path, cfg.save_folder)) if file_h.folder_path else ""
        dialog = ConvertSettingsDialog(self, self.app_state, default_dir)
        if not dialog.exec():
            return

        base = Path(dialog.folder_path)
        train_ratio = dialog.train_ratio
        copy_images = dialog.copy_images
        start_time = datetime.now()

        # 0) 清掉上一次轉檔留下的 split。不清的話, 這次重新洗牌後同一張圖可能被分到
        # 另一邊, 舊的那份卻還留在原位 —— 標籤已經被搬走, 於是那張圖變成「有物件卻
        # 沒有標籤」的背景圖, 同時又同時存在於 train 與 val (資料洩漏)。
        if not self._clear_previous_split(base):
            return

        # 1) 轉換 VOC XML → YOLO txt（先輸出到暫存 labels/ 下），顯示進度條
        tmp_labels = base / YOLO_LABELS_FOLDER
        tmp_labels.mkdir(parents=True, exist_ok=True)

        progress = QProgressDialog("正在轉換 VOC → YOLO ...", "取消", 0, 100, self)
        progress.setWindowTitle("轉換進度")
        progress.setMinimumDuration(0)
        progress.setValue(0)

        canceled = False

        def on_progress(current: int, total: int):
            nonlocal canceled
            if progress.wasCanceled():
                canceled = True
                return
            progress.setMaximum(total)
            progress.setValue(current)
            progress.setLabelText(f"正在轉換 VOC → YOLO ... ({current}/{total})")
            QApplication.processEvents()

        stats = file_h.convertVocInFolder(
            str(base), tmp_labels, self.app_state, progress_callback=on_progress
        )
        progress.close()

        if canceled:
            self.statusbar.showMessage("轉換已取消")
            return

        # 寫入未對應的 class_name 記錄檔
        not_match_path = None
        if stats.not_matched:
            not_match_name = f"not_match_{start_time.strftime('%Y_%m%d_%H%M%S')}.txt"
            not_match_path = base / not_match_name
            with open(not_match_path, "w", encoding="utf-8") as f:
                for image_filename, class_name in stats.not_matched:
                    f.write(f"{image_filename}\t{class_name}\n")
            log.w(f"未對應的 class_name 已寫入: {not_match_path}")

        # 2) 只留實際出現的類別, 並把 class id 壓成 0..n-1 連號。
        # class mapping 裡沒用到的類別不只讓模型多學幾個空類別: optimizer=auto 是用
        # nc 算學習率的 (lr = 0.002*5/(4+nc)), nc 從 2 變 13 學習率就掉了 2.8 倍。
        counts = file_h.count_label_classes(tmp_labels)
        if not counts:
            QMessageBox.warning(
                self,
                "Warning",
                "轉換後沒有任何標註可用，dataset 會全是背景圖，無法訓練。\n"
                "請確認 Class Mapping 有涵蓋標註實際使用的 class name"
                + (f"\n\n未對應清單: {not_match_path.name}" if not_match_path else ""),
            )
            return
        categories = settings.class_names.categories  # {name: id}
        old_id_to_name = {v: k for k, v in categories.items()}
        used_ids = sorted(counts)
        id_map = {old: new for new, old in enumerate(used_ids)}
        file_h.remap_label_classes(tmp_labels, id_map)
        id_to_name = {
            id_map[old]: old_id_to_name.get(old, f"class_{old}") for old in used_ids
        }
        class_counts = {id_to_name[id_map[old]]: counts[old] for old in used_ids}

        # 3) 收集有對應 label 的圖片並切分 train / val
        image_files = sorted(
            f for f in base.iterdir()
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS
        )
        paired = [
            f for f in image_files
            if (tmp_labels / f"{f.stem}.txt").exists()
        ]
        if not paired:
            QMessageBox.warning(self, "Warning", "沒有找到成功轉換的圖片/標籤配對")
            return
        if len(paired) < 2:
            QMessageBox.warning(
                self,
                "Warning",
                "只有 1 張可用的圖片，無法切出 val set。\n"
                "val 是空的 (或與 train 相同) 會讓 early stopping 與 best.pt 的挑選失去意義，"
                "請至少準備 2 張已標註的圖片",
            )
            return

        train_files, val_files, grouped = split_train_val(paired, train_ratio)

        # 4) 建立目錄結構並移動檔案
        for split_name, files in [("train", train_files), ("val", val_files)]:
            if not files:
                continue
            img_dir = base / "images" / split_name
            lbl_dir = base / "labels" / split_name
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for img_path in files:
                txt_path = tmp_labels / f"{img_path.stem}.txt"
                if copy_images:
                    shutil.copy2(str(img_path), str(img_dir / img_path.name))
                else:
                    shutil.move(str(img_path), str(img_dir / img_path.name))
                shutil.move(str(txt_path), str(lbl_dir / txt_path.name))

        # 清除暫存 labels/ 下殘留的孤兒 txt (圖片已被搬走的舊標籤), 以及已搬空的資料夾
        for orphan in tmp_labels.glob("*.txt"):
            try:
                orphan.unlink()
            except Exception as e:
                log.w(f"刪除殘留標籤失敗 ({orphan}): {e}")
        if tmp_labels.exists() and not any(tmp_labels.iterdir()):
            tmp_labels.rmdir()

        # ultralytics 的 labels/*.cache 只用「檔案大小總和 + 路徑字串」當 hash, 只改
        # class id 的話 hash 可能不變而沿用舊快取, 訓練吃到的還是上一版標籤。
        for cache in base.glob("labels/*.cache"):
            try:
                cache.unlink()
                log.i(f"已刪除舊的標籤快取: {cache}")
            except Exception as e:
                log.w(f"刪除標籤快取失敗 ({cache}): {e}")

        # 5) 產生 dataset yaml
        data_yaml = {"path": str(base.resolve())}
        data_yaml["train"] = "images/train"
        data_yaml["val"] = "images/val"
        data_yaml["nc"] = len(id_to_name)
        data_yaml["names"] = id_to_name

        yaml_name = f"dataset_{start_time.strftime('%Y_%m%d_%H%M%S')}.yaml"
        yaml_path = base / yaml_name
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.dump(data_yaml, f)

        # 6) 顯示轉換結果摘要
        val_labels = sum(
            file_h.count_label_classes(base / "labels" / "val").values()
        )
        self._show_convert_summary(
            id_to_name, class_counts, len(train_files), len(val_files), val_labels,
            grouped, yaml_name, stats, not_match_path,
        )

    def _clear_previous_split(self, base: Path) -> bool:
        """轉檔前清掉既有的 images/labels split（有內容時先問過使用者）

        Args:
            base: dataset 根目錄

        Returns:
            bool: True 表示可以繼續轉檔; False 表示使用者取消
        """
        split_dirs = [
            base / "images" / "train", base / "images" / "val",
            base / "labels" / "train", base / "labels" / "val",
        ]
        existing = [d for d in split_dirs if d.is_dir() and any(d.iterdir())]
        if not existing:
            return True

        reply = QMessageBox.question(
            self,
            "已有舊的 dataset split",
            "偵測到上一次轉檔留下的 images/train、labels/val 等資料夾。\n\n"
            "保留舊檔會出問題：這次重新洗牌後同一張圖可能換到另一邊，"
            "舊的那份卻還留在原位而標籤已被搬走 —— 那張圖會變成「有物件卻沒標籤」的"
            "背景圖，同時又同時存在於 train 與 val。\n\n"
            "要清空這些資料夾後重建嗎？(原始圖片與 VOC XML 不會被刪除)",
        )
        if reply != QMessageBox.StandardButton.Yes:
            self.statusbar.showMessage("轉換已取消 (保留舊的 dataset split)")
            return False

        for d in [base / "images", base / "labels"]:
            for sub in ("train", "val"):
                target = d / sub
                if not target.is_dir():
                    continue
                try:
                    shutil.rmtree(target)
                    log.i(f"已清除舊的 split: {target}")
                except Exception as e:
                    log.e(f"清除舊的 split 失敗 ({target}): {e}")
                    QMessageBox.warning(
                        self, "Warning", f"無法清除 {target}，請手動刪除後重試"
                    )
                    return False
        for cache in base.glob("labels/*.cache"):
            try:
                cache.unlink()
            except Exception as e:
                log.w(f"刪除標籤快取失敗 ({cache}): {e}")
        return True

    def _show_convert_summary(
        self,
        id_to_name: dict[int, str],
        class_counts: dict[str, int],
        train_count: int,
        val_count: int,
        val_labels: int,
        grouped: bool,
        yaml_name: str,
        stats: ConvertStats,
        not_match_path: Path | None,
    ):
        """顯示 VOC → YOLO 轉換完成的摘要對話框

        Args:
            id_to_name: 重新編號後的 {class_id: class_name}
            class_counts: {class_name: 標註筆數}
            train_count: train 圖片數
            val_count: val 圖片數
            val_labels: val 的標註筆數
            grouped: split 是否成功依來源分組 (False 代表來源只有一組)
            yaml_name: 產生的 dataset yaml 檔名
            stats: 轉換統計
            not_match_path: 未對應清單的路徑
        """
        total_labels = sum(class_counts.values())
        lines = ["轉換完成\n"]
        lines.append(f"  Train: {train_count} 張, Val: {val_count} 張")
        lines.append(f"  標註總數: {total_labels} 筆 (val: {val_labels} 筆)")
        if stats.background:
            ratio = stats.background / (train_count + val_count) * 100
            lines.append(f"  背景圖 (無框): {stats.background} 張, 佔 {ratio:.0f}%")
        lines.append(f"  Dataset YAML: {yaml_name}")
        lines.append("")
        lines.append("── Class 對應表 (只含實際出現的類別) ──")
        for cid, cname in id_to_name.items():
            lines.append(f"  {cid}: {cname}  ({class_counts.get(cname, 0)} 筆)")

        warns = []
        # val 太小的話, 某一輪僥倖的高分就會把 best_epoch 釘住, patience 隨後把訓練
        # 砍掉, best.pt 也留在那個雜訊點
        if val_count < 20 or val_labels < 50:
            warns.append(
                f"val 只有 {val_count} 張 / {val_labels} 筆標註，mAP 會被雜訊主導 —— "
                "early stopping 可能提早砍掉訓練，best.pt 也可能挑到僥倖的那一輪。"
                "建議累積更多標註後再訓練"
            )
        if not grouped:
            warns.append(
                "所有圖片都來自同一個來源 (同一段影片或同一張原圖的裁切)，無法分組切分，"
                "已退回逐檔隨機切。val 與 train 高度相似，分數會明顯偏樂觀"
            )
        if stats.background and stats.background / (train_count + val_count) > 0.5:
            warns.append(
                f"背景圖佔了 {stats.background / (train_count + val_count) * 100:.0f}%，"
                "比例過高會讓模型傾向不偵測 (建議控制在 10% 上下)"
            )
        if stats.unmatched_only:
            warns.append(
                f"{len(stats.unmatched_only)} 張圖的框全數對不上 Class Mapping，"
                "已整張排除在 dataset 外 (若寫成空標籤，圖裡的物件會被當背景教給模型)"
            )
        if stats.seg_dedup:
            warns.append(
                f"seg 輸出時去掉了 {stats.seg_dedup} 筆與 polygon 重複的 bndbox "
                "(label mode = all 會把同一物件同時存成兩種標註)"
            )
        if stats.bbox_from_polygon:
            warns.append(
                f"有 {stats.bbox_from_polygon} 個只有 polygon 的標註已用外接框補成 bbox"
                + (
                    f"，另有 {stats.bbox_dedup} 個 polygon 與既有 bndbox 重複而略過"
                    if stats.bbox_dedup else ""
                )
            )
        if stats.not_matched and not_match_path:
            unique_names = sorted({cn for _, cn in stats.not_matched})
            warns.append(
                f"有 {len(stats.not_matched)} 筆標註的 class_name 未對應到 categories: "
                + ", ".join(unique_names)
                + f"\n   詳細記錄: {not_match_path.name}"
            )

        if warns:
            lines.append("")
            lines.append("── 注意 ──")
            for w in warns:
                lines.append(f"⚠ {w}")

        QMessageBox.information(self, "VOC → YOLO 轉換結果", "\n".join(lines))
        self.statusbar.showMessage(
            f"轉換完成 — train: {train_count}, val: {val_count}, "
            f"標註 {total_labels} 筆, yaml: {yaml_name}"
        )

    def categorize_media(self):
        """開啟 Categorize Media 對話框，依 YOLO 偵測結果分類媒體檔案"""
        default_folder = str(file_h.folder_path) if file_h.folder_path else ""
        default_model = settings.models.model_path or ""
        dialog = CategorizeMediaDialog(self, default_folder, default_model)
        dialog.exec()

    def train_yolo(self):
        """開啟 Train YOLO 對話框，設定參數並啟動 ultralytics 訓練"""
        default_folder = ""
        if file_h.folder_path:
            # 優先用 dataset 轉換的輸出 (save_folder)，沒有再退回目前資料夾
            converted = Path(file_h.folder_path, cfg.save_folder)
            default_folder = str(converted) if converted.is_dir() else str(file_h.folder_path)
        dialog = TrainYoloDialog(self, default_folder)
        dialog.exec()

    def _update_frame_label(self):
        """更新狀態列的「目前幀 / 總幀數」; 非影片時清空"""
        iw = self.image_widget
        if iw.file_type != FileType.VIDEO or not iw.cap:
            self.frame_label.setText("")
            return
        total = iw.total_frames
        current = iw.current_frame_index()
        if total > 0:
            # 標籤要跟畫面一致: 剛載入時 cbVideoLoaded 會把 cap 位置 seek 回 0,
            # 但畫面上顯示的是已經讀出來的第一幀, 所以下限取 1; seek 到尾端時
            # POS_FRAMES 也可能超過總數, 一併夾住
            current = max(1, min(current, total))
            self.frame_label.setText(f"frame {current} / {total}")
        else:
            # 總幀數探測不到時仍報目前位置, 至少看得出播到哪
            self.frame_label.setText(f"frame {current}")

    def cbViewChanged(self, zoom: float):
        """畫布縮放 / 平移後更新狀態列的倍率指示

        Args:
            zoom: 目前的縮放倍率 (1.0 = 原圖 1 pixel 對 1 螢幕 pixel)
        """
        self.zoom_label.setText(f"zoom {zoom * 100:.0f}%")

    def cbWheelEvent(self, wheel_up):
        """Ctrl+滾輪 切換檔案 (單純滾輪已改為縮放)

        Args:
            wheel_up: 是否往上滾 (往上 = 上一個檔案)
        """
        if self.app_state.auto_save or g_param.user_labeling:
            self.saveImgAndLabels()
        if wheel_up:
            self.show_image(ShowImageCmd.PREV)
        else:
            self.show_image(ShowImageCmd.NEXT)

    def cbMousePress(self, event):
        if self.play_state == PlayState.PLAY:
            self.play_state = PlayState.PAUSE

    def cbVideoLoaded(self, total_msec: int):
        """Callback when a video is loaded."""
        # setRange 必須在 blockSignals 之後: 換到比目前播放位置更短的影片時, Qt 會把
        # value clamp 進新範圍並發出 valueChanged, 進而讓 set_media_position 對剛開好
        # 的 cap seek 到尾端、read 失敗, load_image 就誤判成載入失敗而彈錯誤 + 畫面全黑
        self.progress_bar.blockSignals(True)
        self.progress_bar.setRange(0, total_msec)
        self.progress_bar.setValue(0)
        self.image_widget.cap.set(cv2.CAP_PROP_POS_MSEC, 0)
        self.progress_bar.blockSignals(False)
        # 依影片 fps 初始化每幀間隔, 避免首次播放前沿用寫死的預設值
        self._update_refresh_interval()
        # 啟用與影片相關的控制項
        self.play_pause_action.setEnabled(True)
        self.progress_bar.setEnabled(True)
        self.speed_control.setEnabled(True)
        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
        self.play_pause_action.setIcon(icon)
        self._update_frame_label()

    def cbImageLoaded(self):
        """Callback when an image is loaded."""
        self.progress_bar.blockSignals(True)
        self.progress_bar.setValue(0)
        self.progress_bar.blockSignals(False)
        # 禁用與影片相關的控制項
        self.play_pause_action.setEnabled(False)
        self.progress_bar.setEnabled(False)
        self.speed_control.setEnabled(False)
        icon = self.style().standardIcon(QStyle.StandardPixmap.SP_TitleBarCloseButton)
        self.play_pause_action.setIcon(icon)
        self._update_frame_label()


def main():
    app = QApplication(sys.argv)
    MainWindow().show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
