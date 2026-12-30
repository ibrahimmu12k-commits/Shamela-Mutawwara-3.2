# -*- coding: utf-8 -*-
"""In-Book Semantic Search ("البحث بالمعنى") Sidebar Section for Opened Books (v3.0).

Non-destructively attaches a dedicated «البحث بالمعنى» tab inside Shamela's native
DisplayBook SideBar (`sidebar.SideBar`) right alongside the literal in-book search tab.
"""
from __future__ import print_function

import traceback

from qtpy import QtCore as C
from qtpy import QtGui as G
from qtpy import QtWidgets as W

from shamela_ext import semantic_engine

_installed = False


class _SemanticSearchWorker(C.QThread):
    finished_search = C.Signal(int, dict, str)

    def __init__(self, req_id, book_id, query, mode, parent=None):
        super(_SemanticSearchWorker, self).__init__(parent)
        self.req_id = int(req_id)
        self.book_id = int(book_id)
        self.query = str(query)
        self.mode = str(mode)
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            res = semantic_engine.search_book_by_meaning(
                self.book_id,
                self.query,
                mode=self.mode,
                max_results=80,
                cancel_fn=lambda: self._cancelled,
            )
            if not self._cancelled:
                self.finished_search.emit(self.req_id, res, "")
        except Exception:
            if not self._cancelled:
                self.finished_search.emit(self.req_id, {}, traceback.format_exc())


class _ResultItemWidget(W.QFrame):
    """Compact RTL result card displaying page ref, relevance badge, matched concepts, and snippet."""

    def __init__(self, item_data, parent=None):
        super(_ResultItemWidget, self).__init__(parent)
        self.setLayoutDirection(C.Qt.RightToLeft)
        self.setFrameShape(W.QFrame.NoFrame)

        lay = W.QVBoxLayout(self)
        lay.setContentsMargins(6, 5, 6, 5)
        lay.setSpacing(3)

        # Header row: page ref + relevance badge
        hdr_lay = W.QHBoxLayout()
        hdr_lay.setContentsMargins(0, 0, 0, 0)
        hdr_lay.setSpacing(6)

        part_s = item_data.get("part") or ""
        pr_page = item_data.get("printed_page") or item_data.get("page_id")
        if part_s and part_s != "1":
            page_txt = "ج {}  ص {}".format(part_s, pr_page)
        else:
            page_txt = "صفحة {}".format(pr_page)

        lbl_page = W.QLabel("<b>{}</b>".format(page_txt))
        lbl_page.setStyleSheet("color: #155799; font-size: 12px;")
        hdr_lay.addWidget(lbl_page)

        pct = int(item_data.get("relevance_pct") or 0)
        badge_bg = "#e6f4ea" if pct >= 80 else ("#fef7e0" if pct >= 65 else "#eef2f6")
        badge_fg = "#137333" if pct >= 80 else ("#9a6700" if pct >= 65 else "#3c4043")
        lbl_pct = W.QLabel("صلة {}%".format(pct))
        lbl_pct.setStyleSheet(
            "background: {}; color: {}; border-radius: 3px; padding: 1px 6px; "
            "font-size: 11px; font-weight: bold;".format(badge_bg, badge_fg)
        )
        hdr_lay.addWidget(lbl_pct)
        hdr_lay.addStretch(1)
        lay.addLayout(hdr_lay)

        # Match provenance line
        m_sum = item_data.get("match_summary") or ""
        if m_sum:
            lbl_match = W.QLabel("طابق: " + m_sum)
            lbl_match.setWordWrap(True)
            lbl_match.setStyleSheet("color: #4f6373; font-size: 11px;")
            lay.addWidget(lbl_match)

        # Highlighted contextual snippet
        lbl_snip = W.QLabel(item_data.get("snippet_html") or "")
        lbl_snip.setTextFormat(C.Qt.RichText)
        lbl_snip.setWordWrap(True)
        lbl_snip.setStyleSheet("color: #202124; font-size: 12px; line-height: 1.4;")
        lay.addWidget(lbl_snip)


class SemanticBookSearchWidget(W.QWidget):
    """Dedicated 'البحث بالمعنى' widget embedded inside DisplayBook's SideBar."""

    def __init__(self, owner, parent=None):
        super(SemanticBookSearchWidget, self).__init__(parent)
        self.owner = owner
        self.book_id = getattr(owner, "book_id", None)
        self._req_seq = 0
        self._worker = None

        self.setLayoutDirection(C.Qt.RightToLeft)
        root = W.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Title header
        title_lbl = W.QLabel("البحث بالمعنى داخل الكتاب")
        f = title_lbl.font()
        f.setBold(True)
        title_lbl.setFont(f)
        title_lbl.setStyleSheet("color: #0d4f25; padding: 2px 0;")
        root.addWidget(title_lbl)

        # Input row
        in_lay = W.QHBoxLayout()
        in_lay.setSpacing(4)
        self.query_edit = W.QLineEdit()
        self.query_edit.setPlaceholderText("اكتب المعنى أو المسألة (مثال: بر الوالدين)...")
        self.query_edit.setClearButtonEnabled(True)
        self.query_edit.returnPressed.connect(self.start_search)
        in_lay.addWidget(self.query_edit, 1)

        self.btn_search = W.QPushButton("بحث")
        self.btn_search.setMinimumHeight(28)
        self.btn_search.clicked.connect(self.start_search)
        in_lay.addWidget(self.btn_search)
        root.addLayout(in_lay)

        # Mode selector row
        mode_lay = W.QHBoxLayout()
        mode_lay.setSpacing(6)
        mode_lbl = W.QLabel("دقة المعنى:")
        mode_lbl.setStyleSheet("font-size: 11px; color: #555;")
        mode_lay.addWidget(mode_lbl)

        self.mode_combo = W.QComboBox()
        self.mode_combo.addItem("دقيق (موصى به — بلا تشويش)", "strict")
        self.mode_combo.addItem("موسّع (تغطية مفاهيمية أوسع)", "expanded")
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        mode_lay.addWidget(self.mode_combo, 1)
        root.addLayout(mode_lay)

        # Status & concept expansion bar
        self.status_lbl = W.QLabel("ابحث بالمعنى أو المفهوم داخل الكتاب المفتوح بدقة عالية.")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #5f6368; font-size: 11px;")
        root.addWidget(self.status_lbl)

        self.concepts_lbl = W.QLabel("")
        self.concepts_lbl.setWordWrap(True)
        self.concepts_lbl.setVisible(False)
        self.concepts_lbl.setStyleSheet(
            "background: #f4f7fa; color: #37474f; border: 1px solid #dce4ec; "
            "border-radius: 4px; padding: 4px 6px; font-size: 11px;"
        )
        root.addWidget(self.concepts_lbl)

        # Results list
        self.results_list = W.QListWidget()
        self.results_list.setAlternatingRowColors(True)
        self.results_list.setSelectionMode(W.QAbstractItemView.SingleSelection)
        self.results_list.setHorizontalScrollBarPolicy(C.Qt.ScrollBarAlwaysOff)
        self.results_list.setSpacing(2)
        self.results_list.itemClicked.connect(self._on_item_activated)
        self.results_list.itemActivated.connect(self._on_item_activated)
        root.addWidget(self.results_list, 1)

    def setBook(self, book_id):
        if self.book_id == book_id:
            return
        self.book_id = book_id
        self._cancel_worker()
        self.results_list.clear()
        self.concepts_lbl.setVisible(False)
        self.status_lbl.setText("ابحث بالمعنى أو المفهوم داخل الكتاب المفتوح بدقة عالية.")

    def closeTab(self):
        self._cancel_worker()

    def _cancel_worker(self):
        w = self._worker
        self._worker = None
        if w is not None:
            w.cancel()
            if w.isRunning():
                w.quit()
                w.wait(500)
            w.deleteLater()

    def _on_mode_changed(self, _idx):
        if self.query_edit.text().strip():
            self.start_search()

    def start_search(self):
        q = self.query_edit.text().strip()
        if not q:
            self.results_list.clear()
            self.concepts_lbl.setVisible(False)
            self.status_lbl.setText("أدخل عبارة أو معنى للبحث داخل هذا الكتاب.")
            return

        bid = getattr(self.owner, "book_id", None) or self.book_id
        if not bid:
            self.status_lbl.setText("لم يُحدد كتاب مفتوح حالياً.")
            return
        self.book_id = int(bid)

        self._cancel_worker()
        self._req_seq += 1
        req_id = self._req_seq
        mode = self.mode_combo.currentData() or "strict"

        self.btn_search.setEnabled(False)
        self.results_list.clear()
        self.status_lbl.setText("جاري البحث بالمعنى وتحليل السياق داخل الكتاب...")

        w = _SemanticSearchWorker(req_id, self.book_id, q, mode, parent=self)
        w.finished_search.connect(self._on_search_finished, C.Qt.QueuedConnection)
        self._worker = w
        w.start()

    def _on_search_finished(self, req_id, payload, err_tb):
        if req_id != self._req_seq:
            return
        self.btn_search.setEnabled(True)
        if err_tb:
            self.status_lbl.setText("حدث خطأ أثناء البحث بالمعنى.")
            traceback.print_exc()
            return

        results = payload.get("results") or []
        elapsed_ms = float(payload.get("elapsed_ms") or 0.0)
        concepts_summary = payload.get("concepts_summary") or ""

        if concepts_summary:
            self.concepts_lbl.setText("المفاهيم المستهدفة: " + concepts_summary)
            self.concepts_lbl.setVisible(True)
        else:
            self.concepts_lbl.setVisible(False)

        self.results_list.clear()
        if not results:
            self.status_lbl.setText(
                "لم يتم العثور على مواضع دقيقة مطابقة لهذا المعنى داخل الكتاب ({:.0f} م.ث). "
                "يمكنك تجربة الوضع «موسّع» أو صياغة المعنى بكلمات أوضح.".format(elapsed_ms)
            )
            return

        self.status_lbl.setText(
            "تم العثور على {} موضعاً مطابقاً للمعنى بدقة ({:.0f} م.ث) — انقر على أي نتيجة للانتقال للصفحة:".format(
                len(results), elapsed_ms
            )
        )

        for item_data in results:
            lw_item = W.QListWidgetItem()
            lw_item.setData(C.Qt.UserRole, int(item_data["page_id"]))
            card = _ResultItemWidget(item_data, self.results_list)
            # Calculate accurate size hint for wrapped RTL text
            avail_w = max(220, self.results_list.viewport().width() - 16)
            card.setFixedWidth(avail_w)
            card.adjustSize()
            sz = card.sizeHint()
            sz.setHeight(max(64, sz.height() + 4))
            lw_item.setSizeHint(sz)
            self.results_list.addItem(lw_item)
            self.results_list.setItemWidget(lw_item, card)

    def _on_item_activated(self, lw_item):
        if lw_item is None:
            return
        pid = lw_item.data(C.Qt.UserRole)
        if not pid:
            return
        try:
            if hasattr(self.owner, "goId"):
                self.owner.goId(int(pid))
            elif hasattr(self.owner, "goPageId"):
                self.owner.goPageId(int(pid))
        except Exception:
            traceback.print_exc()


def _attach_semantic_tab_to_sidebar(sb):
    """Attach the 'البحث بالمعنى' button and panel cleanly to an instance of sidebar.SideBar."""
    if getattr(sb, "_semantic_search_attached", False):
        return
    sb._semantic_search_attached = True

    import customs

    sb.semanticPanel = None
    btn = customs.customToolButton(
        ":/icons/search.png",
        "البحث بالمعنى داخل الكتاب المفتوح",
        slot=sb.showSemanticSearch,
        iconsize=18,
        text="معنى",
        text_below=False,
    )
    btn.setObjectName("shamelaExtSemanticSearchButton")
    btn.setCheckable(True)
    btn.setAutoRaise(True)
    btn.setToolTip("البحث بالمعنى داخل الكتاب المفتوح (يستهدف المعنى والمرادفات والجذور بدقة عالية)")
    btn.setStyleSheet(
        "QToolButton { color: #0d5c2b; font-weight: bold; padding: 1px 6px; } "
        "QToolButton:checked { background: #e3f5e9; border: 1px solid #59a876; border-radius: 3px; }"
    )
    sbtn = getattr(sb, "searchButton", None)
    if sbtn is not None and sbtn.height() > 0:
        btn.setFixedHeight(max(26, sbtn.height()))
    sb.semanticButton = btn

    grp = getattr(sb, "group", None)
    existing_btns = list(grp.buttons()) if grp is not None else []
    if grp is not None:
        grp.addButton(btn)

    row = getattr(sb, "buttonsRow", None)
    if row is not None and hasattr(row, "fill") and existing_btns:
        try:
            insert_at = (existing_btns.index(sbtn) + 1) if (sbtn in existing_btns) else min(2, len(existing_btns))
            ordered = list(existing_btns)
            ordered.insert(insert_at, btn)
            # Pin titleButton, searchButton, AND semanticButton so they never collapse into overflow!
            overflow = ordered[: insert_at + 1 : -1] if len(ordered) > insert_at + 1 else []
            row.fill(ordered + [0], overflow=overflow)
            return
        except Exception:
            traceback.print_exc()

    if row is not None:
        if hasattr(row, "addButton"):
            row.addButton(btn)
        elif hasattr(row, "addWidget"):
            row.addWidget(btn)
        elif row.layout() is not None:
            row.layout().addWidget(btn)


def install_semantic_book_search():
    global _installed
    if _installed:
        return
    try:
        import sidebar as sb_mod
        SideBar = sb_mod.SideBar
        if getattr(SideBar, "_shamela_ext_semantic_patched", False):
            _installed = True
            return

        orig_init = SideBar.__init__
        orig_view_changed = SideBar.viewChanged
        orig_close_tab = SideBar.closeTab

        def show_semantic_search(self):
            if getattr(self, "semanticPanel", None) is None:
                self.semanticPanel = SemanticBookSearchWidget(self.owner, self)
                self.pages.addWidget(self.semanticPanel)
            else:
                self.semanticPanel.setBook(getattr(self.owner, "book_id", None))
            self.pages.setCurrentWidget(self.semanticPanel)
            btn = getattr(self, "semanticButton", None)
            if btn is not None and not btn.isChecked():
                btn.setChecked(True)
            try:
                self.semanticPanel.query_edit.setFocus()
                self.semanticPanel.query_edit.selectAll()
            except Exception:
                pass

        def patched_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            try:
                _attach_semantic_tab_to_sidebar(self)
            except Exception:
                traceback.print_exc()

        def patched_view_changed(self, *args, **kwargs):
            res = orig_view_changed(self, *args, **kwargs)
            try:
                panel = getattr(self, "semanticPanel", None)
                if panel is not None:
                    panel.setBook(getattr(self.owner, "book_id", None))
            except Exception:
                traceback.print_exc()
            return res

        def patched_close_tab(self, *args, **kwargs):
            try:
                panel = getattr(self, "semanticPanel", None)
                if panel is not None:
                    panel.closeTab()
            except Exception:
                pass
            return orig_close_tab(self, *args, **kwargs)

        SideBar.showSemanticSearch = show_semantic_search
        SideBar.__init__ = patched_init
        SideBar.viewChanged = patched_view_changed
        SideBar.closeTab = patched_close_tab
        SideBar._shamela_ext_semantic_patched = True
        _installed = True
    except Exception:
        traceback.print_exc()
