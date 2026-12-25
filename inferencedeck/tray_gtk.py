"""InferenceDeck's Linux tray: draws the shared menu (tray_menu.py) with GTK and AppIndicator.

Needs the distribution's PyGObject packages (see frontends/linux/README.md), so it
normally runs on the system Python via frontends/linux/inferencedeck_tray.py.
"""

from __future__ import annotations

import sys
import threading
from typing import Any

from .tray import ApiClient, TrayController, ensure_web, open_path, run_poll
from .tray_menu import Entry, Shell, menu_entries, signature

ICONS = {"running": "media-playback-start", "paused": "media-playback-pause", "idle": "cpu", "error": "dialog-error"}


def _shape(entries: list[Entry]) -> tuple:
    """What can't be changed on a drawn GTK item: its kind and its submenu's layout."""
    return tuple((e.separator, e.checked is None, _shape(e.children) if e.children is not None else None) for e in entries)


class MenuView:
    """A Gtk.Menu kept in step with the entries.

    Items are updated in place while the layout is unchanged, so a menu that is
    open doesn't close or jump when a number in it changes.
    """

    def __init__(self, gtk: Any) -> None:
        self.gtk = gtk
        self.menu = gtk.Menu()
        self.shape: tuple | None = None
        self.items: list[Any] = []
        self.entries: list[Entry] = []
        self.submenus: dict[int, MenuView] = {}
        self.updating = False

    def update(self, entries: list[Entry]) -> None:
        self.entries = entries
        shape = _shape(entries)
        if shape != self.shape:
            self._build(entries)
            self.shape = shape
        self.updating = True  # set_active fires "activate"; that is not a click
        try:
            for index, (item, entry) in enumerate(zip(self.items, entries)):
                if entry.separator:
                    continue
                if item.get_label() != entry.label:
                    item.set_label(entry.label)
                item.set_sensitive(entry.enabled)
                if entry.checked is not None:
                    item.set_active(entry.checked)
                if entry.children is not None:
                    self.submenus[index].update(entry.children)
        finally:
            self.updating = False

    def _build(self, entries: list[Entry]) -> None:
        for item in self.items:
            self.menu.remove(item)
        self.items, self.submenus = [], {}
        for index, entry in enumerate(entries):
            if entry.separator:
                item = self.gtk.SeparatorMenuItem()
            else:
                item = (self.gtk.MenuItem if entry.checked is None else self.gtk.CheckMenuItem)(label=entry.label)
                if entry.children is not None:
                    self.submenus[index] = MenuView(self.gtk)
                    item.set_submenu(self.submenus[index].menu)
                else:
                    item.connect("activate", self._clicked, index)
            self.menu.append(item)
            self.items.append(item)
        self.menu.show_all()

    def _clicked(self, item: Any, index: int) -> None:
        if self.updating:
            return
        entry = self.entries[index]
        if entry.checked is not None:
            # GTK flips the mark on click; show the real state until it changes.
            self.updating = True
            item.set_active(entry.checked)
            self.updating = False
        if entry.action:
            entry.action()


def main() -> int:
    try:
        import gi

        gi.require_version("Gtk", "3.0")
        gi.require_version("AyatanaAppIndicator3", "0.1")
        gi.require_version("Notify", "0.7")
        from gi.repository import AyatanaAppIndicator3 as AppIndicator
        from gi.repository import Gdk, GLib, Gtk, Notify
    except (ImportError, ValueError) as exc:
        sys.stderr.write(
            f"inferencedeck-tray: {exc}\n"
            "The Linux tray needs PyGObject from your distribution, for example on Debian/Ubuntu:\n"
            "  sudo apt install python3-gi gir1.2-ayatanaappindicator3-0.1 gir1.2-gtk-3.0 gir1.2-notify-0.7\n"
            "then run it with the system Python:\n"
            "  /usr/bin/python3 frontends/linux/inferencedeck_tray.py\n"
        )
        return 1
    if not Gtk.init_check()[0]:
        sys.stderr.write("inferencedeck-tray: no desktop display is available\n")
        return 1
    Notify.init("InferenceDeck")

    def notify(message: str) -> None:
        def show() -> bool:
            try:
                Notify.Notification.new("InferenceDeck", message, "cpu").show()
            except GLib.Error as exc:  # no notification service must not break the tray
                sys.stderr.write(f"inferencedeck tray notification: {exc}\n")
            return False

        GLib.idle_add(show)

    def launch(target: str) -> None:
        try:
            open_path(target)
        except OSError as exc:
            notify(str(exc))

    def show_command(command: str) -> None:
        clipboard = Gtk.Clipboard.get(Gdk.SELECTION_CLIPBOARD)
        clipboard.set_text(command, -1)
        clipboard.store()
        dialog = Gtk.MessageDialog(message_type=Gtk.MessageType.INFO, buttons=Gtk.ButtonsType.OK,
                                   text="Active command (copied to the clipboard)")
        dialog.format_secondary_text(command)
        dialog.connect("response", lambda d, _r: d.destroy())
        dialog.show()

    api = ApiClient()
    stop = threading.Event()
    view = MenuView(Gtk)
    drawn: list[Any] = [None]
    shell = Shell(open_web=lambda page="": launch(api.base_url + page), open_url=launch, open_path=launch,
                  show_command=show_command, quit=Gtk.main_quit)
    indicator = AppIndicator.Indicator.new("inferencedeck", ICONS["idle"], AppIndicator.IndicatorCategory.APPLICATION_STATUS)

    def draw() -> bool:
        look = (controller.state.kind, signature(controller))
        if look != drawn[0]:
            drawn[0] = look
            view.update(menu_entries(controller, shell))
            indicator.set_icon_full(ICONS[controller.state.kind], controller.state.kind)
            indicator.set_title(f"InferenceDeck — {controller.state.status_text()}")
        return False

    # State changes come from worker threads; GTK may only be touched from its own.
    controller = TrayController(api, notify, on_change=lambda: GLib.idle_add(draw))
    draw()
    indicator.set_menu(view.menu)
    indicator.set_status(AppIndicator.IndicatorStatus.ACTIVE)

    def poll() -> None:
        ensure_web(api)
        run_poll(controller, stop)

    threading.Thread(target=poll, daemon=True).start()
    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass
    stop.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
