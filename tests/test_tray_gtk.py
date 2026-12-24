"""The Linux tray's menu on real GTK widgets (needs PyGObject and a display, e.g. xvfb-run)."""

from __future__ import annotations

import unittest

try:
    import gi

    gi.require_version("Gtk", "3.0")
    from gi.repository import Gtk

    HAS_GTK = bool(Gtk.init_check()[0])
except (ImportError, ValueError):
    HAS_GTK = False

from inferencedeck.tray_gtk import MenuView
from inferencedeck.tray_menu import SEPARATOR, Entry


@unittest.skipUnless(HAS_GTK, "needs PyGObject, GTK 3 and a display")
class MenuViewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.clicks: list[str] = []
        self.view = MenuView(Gtk)

    def entries(self, label: str, checked: bool, *more: Entry) -> list[Entry]:
        return [Entry(label, lambda: self.clicks.append(label)), SEPARATOR,
                Entry("Model", children=[Entry("8K", lambda: self.clicks.append("8K"), checked=checked)]), *more]

    def test_updates_in_place_and_only_reports_real_clicks(self) -> None:
        self.view.update(self.entries("a", False))
        first = self.view.items[0]
        self.view.update(self.entries("b", True))
        self.assertIs(self.view.items[0], first)  # an open menu isn't torn down
        self.assertEqual(first.get_label(), "b")
        self.assertEqual(self.clicks, [])  # syncing a check mark is not a click
        first.activate()
        size = self.view.submenus[2].items[0]
        size.activate()
        self.assertEqual(self.clicks, ["b", "8K"])
        self.assertTrue(size.get_active())  # the mark waits for the real state

    def test_a_new_layout_rebuilds(self) -> None:
        self.view.update(self.entries("a", False))
        self.view.update(self.entries("a", False, Entry("Exit")))
        self.assertEqual([i.get_label() for i in self.view.menu.get_children()][-1], "Exit")
        self.assertEqual(len(self.view.menu.get_children()), 4)


if __name__ == "__main__":
    unittest.main()
